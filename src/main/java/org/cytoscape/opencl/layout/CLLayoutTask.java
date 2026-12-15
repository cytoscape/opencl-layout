package org.cytoscape.opencl.layout;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

import org.cytoscape.cycl.CyCLDevice;
import org.cytoscape.cycl.CyCLFactory;
import org.cytoscape.model.CyNode;
import org.cytoscape.opencl.layout.LayoutGraph.Component;
import org.cytoscape.view.layout.AbstractParallelPartitionLayoutTask;
import org.cytoscape.view.layout.LayoutEdge;
import org.cytoscape.view.layout.LayoutNode;
import org.cytoscape.view.layout.LayoutPartition;
import org.cytoscape.view.model.CyNetworkView;
import org.cytoscape.view.model.View;
import org.cytoscape.view.presentation.property.BasicVisualLexicon;
import org.cytoscape.work.TaskMonitor;
import org.cytoscape.work.undo.UndoSupport;

/**
 * This class implements the Prefuse force-directed layout algorithm using OpenCL.
 * 
 * @see <a href="http://prefuse.org">Prefuse web site</a>
 */
public class CLLayoutTask extends AbstractParallelPartitionLayoutTask 
{
	private static final long RANDOM_SEED = 123;

	/** Larger components are laid out by themselves, because the kernels for a single component are better for them */
	private static final int MAX_COMBINED_SIZE = 2000;

	/** The most pairs of nodes to compare at a time, so that the device doesn't stop responding */
	private static final long MAX_COMBINED_PAIRS = 400_000_000;

	private final CLLayoutContext context;
	private final CyCLFactory cycl;

	// These are used by several threads, and are guarded by this lock
	private final Object sync = new Object();
	private Map<LayoutPartition, Component> results;
	private Throwable failure;

	/**
	 * Creates a new ForceDirectedLayout object.
	 */
	public CLLayoutTask(final String displayName, 
						final CyCLFactory cycl,
						final CyNetworkView networkView, 
						final Set<View<CyNode>> nodesToLayOut,
						final CLLayoutContext context,
						final String attrName, 
						final UndoSupport undo) 
	{
		super(displayName, context.singlePartition, networkView, nodesToLayOut, attrName, undo);

		this.context = context;
		this.cycl = cycl;

		edgeWeighter = context.edgeWeighter;
		edgeWeighter.setWeightAttribute(layoutAttribute);

		// The nodes are normally moved back to where their center was, but that would lose the new positions 
		// if any of the old ones aren't valid.
		for (View<CyNode> node: this.nodesToLayOut)
			if (!isFinite(node.getVisualProperty(BasicVisualLexicon.NODE_X_LOCATION)) || 
				!isFinite(node.getVisualProperty(BasicVisualLexicon.NODE_Y_LOCATION)))
				recenter = false;
	}

	private static boolean isFinite(Double value) 
	{
		return value != null && Double.isFinite(value);
	}

	@Override
	public void doLayout(TaskMonitor taskMonitor) 
	{
		super.doLayout(taskMonitor);

		// The superclass only prints exceptions, and then says that the layout finished
		synchronized (sync) 
		{
			if (failure != null)
				throw new RuntimeException("The OpenCL layout failed, so the nodes weren't moved. " +
						"You can use the Prefuse Force Directed Layout instead. " + failure.getMessage(), failure);
		}
	}

	/** 
	 * The superclass calls this from several threads. All of the partitions are laid out by the first call, because it's
	 * much faster to do small ones together, and the device can only be used by one thread at a time. 
	 */
	@Override
	public void layoutPartition(LayoutPartition partition) 
	{
		Component component;
		synchronized (sync) 
		{
			if (results == null) 
			{
				results = new HashMap<>();
				try 
				{
					if (!layoutPartitions(partitionList))
						results.clear();
				} 
				catch (Throwable e) 
				{
					logger.error("OpenCL layout failed", e);
					failure = e;
					results.clear();
					cancelled = true; // This stops the superclass from moving the partitions
				}
			}
			component = results.remove(partition);
		}

		if (component == null || cancelled)
			return;

		partition.resetNodes(); // reset the nodes so we get the new average location
		List<LayoutNode> nodes = partition.getNodeList();
		for (int i = 0; i < nodes.size(); i++) 
		{
			LayoutNode node = nodes.get(i);
			if (!node.isLocked()) 
			{
				node.setX(component.x[i]);
				node.setY(component.y[i]);
				partition.moveNodeToLocation(node);
			}
		}
	}

	/** @return false if it was cancelled */
	private boolean layoutPartitions(List<LayoutPartition> partitions) 
	{
		CyCLDevice device = cycl.getDevice(); // The preferred one, which can change
		logger.debug("The OpenCL layout is using " + device.getName());

		List<Component> components = new ArrayList<>();
		for (LayoutPartition partition: partitions) 
		{
			if (cancelled)
				return false;
			if (partition.nodeCount() > 1) // The superclass ignores the others
			{
				Component component = createComponent(partition);
				results.put(partition, component);
				components.add(component);
			}
		}

		taskMonitor.setStatusMessage("Moving nodes");
		List<List<Component>> groups = combine(components);
		int repulsiveIterations = Math.max(0, context.numIterationsEdgeRepulsive);
		double iterations = (double)(context.numIterations + repulsiveIterations) * groups.size();
		for (int i = 0; i < groups.size(); i++) 
		{
			int previous = i * (context.numIterations + repulsiveIterations);
			LayoutGraph graph = new LayoutGraph(groups.get(i), 
					(float)context.defaultNodeMass, (float)context.defaultSpringCoefficient, (float)context.defaultSpringLength);
			try (Simulation simulation = new Simulation(device, graph, repulsiveIterations > 0)) 
			{
				if (!simulation.run(context.numIterations, repulsiveIterations, 
									() -> cancelled, done -> taskMonitor.setProgress((previous + done) / iterations)))
					return false;
			}
			graph.updateComponents();
		}
		return true;
	}

	private Component createComponent(LayoutPartition partition) 
	{
		partition.calculateEdgeWeights();

		List<LayoutNode> nodes = partition.getNodeList();
		List<LayoutEdge> edges = partition.getEdgeList();
		if (context.isDeterministic) 
		{
			Collections.sort(nodes);
			Collections.sort(edges);
		}

		Map<LayoutNode, Integer> indices = new HashMap<>();
		float[] x = new float[nodes.size()], y = new float[nodes.size()];
		for (int i = 0; i < nodes.size(); i++) 
		{
			indices.put(nodes.get(i), i);
			x[i] = (float)nodes.get(i).getX();
			y[i] = (float)nodes.get(i).getY();
		}

		// This doesn't use LayoutNode.getNeighbors() because it includes edges that aren't in the list if their weights are
		// outside of the cutoffs.
		int[] sources = new int[edges.size()], targets = new int[edges.size()];
		float[] lengths = new float[edges.size()];
		for (int i = 0; i < edges.size(); i++) 
		{
			LayoutEdge edge = edges.get(i);
			Integer source = indices.get(edge.getSource()), target = indices.get(edge.getTarget());
			if (source != null && target != null) // Otherwise it's from node 0 to itself, which is ignored 
			{
				sources[i] = source;
				targets[i] = target;
			}
			lengths[i] = (float)(context.defaultSpringLength / edge.getWeight());
		}

		Component component = new Component(x, y, sources, targets, lengths);
		Random random = new Random(RANDOM_SEED);
		if (context.fromScratch)
			component.setRandomPositions(random);
		else
			component.separateNodes(random);
		return component;
	}

	/** Groups small components so that they can be laid out at the same time */
	static List<List<Component>> combine(List<Component> components) 
	{
		List<List<Component>> groups = new ArrayList<>();
		List<Component> group = null;
		long pairs = 0;
		for (Component component: components) 
		{
			long size = component.size();
			if (size > MAX_COMBINED_SIZE) 
			{
				groups.add(List.of(component));
				continue;
			}
			if (group == null || pairs + size * size > MAX_COMBINED_PAIRS) 
			{
				group = new ArrayList<>();
				groups.add(group);
				pairs = 0;
			}
			group.add(component);
			pairs += size * size;
		}
		return groups;
	}

	@Override
	public String toString() 
	{
		return CLLayout.ALGORITHM_DISPLAY_NAME;
	}
}
