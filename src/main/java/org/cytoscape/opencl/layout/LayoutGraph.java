package org.cytoscape.opencl.layout;

import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

/**
 * One or more separate components of a network, as the arrays that the OpenCL kernels use. The components are laid out
 * at the same time, but don't affect each other.
 */
class LayoutGraph 
{
	/** The kernels can read this many values at a time, so arrays are padded to a multiple of it */
	static final int PADDING = 16;

	/** The nodes and edges that are connected to each other. Edges refer to nodes by their index in x and y. */
	static class Component 
	{
		final float[] x, y;
		final int[] sources, targets;
		final float[] lengths;

		/**
		 * @param x, y The nodes' initial positions, which are replaced by the result
		 * @param lengths The edges' preferred lengths. The default is used for any that aren't valid.
		 */
		Component(float[] x, float[] y, int[] sources, int[] targets, float[] lengths) 
		{
			this.x = x;
			this.y = y;
			this.sources = sources;
			this.targets = targets;
			this.lengths = lengths;
		}

		int size() 
		{
			return x.length;
		}

		void setRandomPositions(Random random) 
		{
			for (int i = 0; i < x.length; i++)
				setRandomPosition(i, 0f, 0f, random);
		}

		private void setRandomPosition(int i, float centerX, float centerY, Random random)
		{
			x[i] = centerX + (random.nextFloat() - 0.5f) * 2f;
			y[i] = centerY + (random.nextFloat() - 0.5f) * 2f;
		}

		/**
		 * Nodes at exactly the same position don't have a direction to push each other in, so they'd never separate.
		 * This moves them slightly, and gives nodes a position if they don't have a valid one.
		 */
		void separateNodes(Random random) 
		{
			double sumX = 0, sumY = 0;
			int valid = 0;
			for (int i = 0; i < x.length; i++)
				if (isValid(i)) 
				{
					sumX += x[i];
					sumY += y[i];
					valid++;
				}
			float centerX = valid == 0 ? 0f : (float)(sumX / valid), centerY = valid == 0 ? 0f : (float)(sumY / valid);

			Set<Long> used = new HashSet<>();
			for (int i = 0; i < x.length; i++) 
			{
				if (!isValid(i))
					setRandomPosition(i, centerX, centerY, random);
				// It's only tried a few times because the positions could be too large to change by this much 
				for (int attempt = 0; attempt < 10 && !used.add(getPositionKey(i)); attempt++)
					setRandomPosition(i, x[i], y[i], random);
			}
		}

		private boolean isValid(int i) 
		{
			return Float.isFinite(x[i]) && Float.isFinite(y[i]);
		}

		private long getPositionKey(int i) 
		{
			// Adding 0 changes -0 to 0
			return ((long)Float.floatToIntBits(x[i] + 0f) << 32) | (Float.floatToIntBits(y[i] + 0f) & 0xFFFFFFFFL);
		}
	}

	private final List<Component> components;
	/** The index in this graph of each component's nodes */
	private final int[][] nodeIndices;

	final int numNodes;
	final int numNodesPadded;
	final float[] nodePosX, nodePosY, nodeMass;

	/** The range of nodes in the same component as each node */
	final int[] componentStart, componentEnd;

	/** Each node's neighbors are edges[edgeOffsets[node]] to edges[edgeOffsets[node] + edgeCounts[node] - 1] */
	final int[] edges, edgeOffsets, edgeCounts;
	final float[] edgeCoeffs, edgeLengths;

	/** Edges for edge repulsion, with one for each pair of connected nodes */
	final int numEdgesUnique;
	final int numEdgesUniquePadded;
	final int[] edgeUniqueSources, edgeUniqueTargets;
	final float[] edgeMass;

	/** The range of unique edges in the same component as each node */
	final int[] componentEdgeStart, componentEdgeEnd;

	LayoutGraph(List<Component> components, float mass, float springCoefficient, float springLength) 
	{
		this.components = components;
		nodeIndices = new int[components.size()][];

		int nodes = 0, maxEdges = 0;
		for (Component component: components)
		{
			nodes = Math.addExact(nodes, component.size());
			maxEdges = Math.addExact(maxEdges, component.sources.length);
		}
		numNodes = nodes;
		numNodesPadded = nextMultipleOf(nodes, PADDING);

		nodePosX = new float[numNodesPadded];
		nodePosY = new float[numNodesPadded];
		nodeMass = new float[numNodesPadded];
		Arrays.fill(nodeMass, 0, numNodes, mass); // It's 0 for the padding, so it doesn't have any effect
		componentStart = new int[numNodes];
		componentEnd = new int[numNodes];
		componentEdgeStart = new int[numNodes];
		componentEdgeEnd = new int[numNodes];
		edgeOffsets = new int[numNodes];
		edgeCounts = new int[numNodes];

		// These are larger than necessary if several edges connect the same nodes 
		int[] neighbors = new int[Math.multiplyExact(maxEdges, 2)];
		float[] coeffs = new float[neighbors.length], lengths = new float[neighbors.length];
		int[] uniqueSources = new int[maxEdges], uniqueTargets = new int[maxEdges];

		int firstNode = 0, numNeighbors = 0, numUnique = 0;
		for (int c = 0; c < components.size(); c++)
		{
			Component component = components.get(c);
			int size = component.size(), firstUnique = numUnique;

			// Each node's edges, including several to the same neighbor
			int[] offsets = new int[size + 1];
			for (int e = 0; e < component.sources.length; e++)
				if (component.sources[e] != component.targets[e]) 
				{
					offsets[component.sources[e] + 1]++;
					offsets[component.targets[e] + 1]++;
				}
			for (int i = 0; i < size; i++)
				offsets[i + 1] += offsets[i];
			int[] next = Arrays.copyOf(offsets, size);
			// The neighbor is the high half and the edge is the low half, to sort them by neighbor 
			long[] nodeEdges = new long[offsets[size]];

			for (int e = 0; e < component.sources.length; e++) 
			{
				int source = component.sources[e], target = component.targets[e];
				if (source != target) 
				{
					nodeEdges[next[source]++] = ((long)target << 32) | e;
					nodeEdges[next[target]++] = ((long)source << 32) | e;
				}
			}

			// Nodes with similar numbers of neighbors are put together, because the device handles them at the same time
			int[] index = new int[size];
			long[] order = new long[size];
			for (int i = 0; i < size; i++)
				order[i] = ((long)countNeighbors(nodeEdges, offsets[i], offsets[i + 1]) << 32) | i;
			Arrays.sort(order);
			for (int i = 0; i < size; i++)
				index[(int)order[i]] = firstNode + i;
			nodeIndices[c] = index;

			for (int i = 0; i < nodeEdges.length; i++)
				nodeEdges[i] = ((long)index[(int)(nodeEdges[i] >> 32)] << 32) | (int)nodeEdges[i];

			for (int i = 0; i < size; i++) 
			{
				int node = (int)order[i], id = firstNode + i;
				nodePosX[id] = component.x[node];
				nodePosY[id] = component.y[node];
				componentStart[id] = firstNode;
				componentEnd[id] = firstNode + size;

				Arrays.sort(nodeEdges, offsets[node], offsets[node + 1]);
				edgeOffsets[id] = numNeighbors;
				for (int e = offsets[node]; e < offsets[node + 1]; ) 
				{
					// Edges to the same neighbor are replaced by a stronger one with their average length 
					int neighbor = (int)(nodeEdges[e] >> 32), count = 0;
					float sum = 0;
					for (; e < offsets[node + 1] && (int)(nodeEdges[e] >> 32) == neighbor; e++, count++) 
					{
						float length = component.lengths[(int)nodeEdges[e]];
						sum += Float.isFinite(length) ? length : springLength;
					}
					neighbors[numNeighbors] = neighbor;
					coeffs[numNeighbors] = count * springCoefficient;
					lengths[numNeighbors] = sum / count;
					numNeighbors++;

					if (id < neighbor)
					{
						uniqueSources[numUnique] = id;
						uniqueTargets[numUnique] = neighbor;
						numUnique++;
					}
				}
				edgeCounts[id] = numNeighbors - edgeOffsets[id];
			}

			Arrays.fill(componentEdgeStart, firstNode, firstNode + size, firstUnique);
			Arrays.fill(componentEdgeEnd, firstNode, firstNode + size, numUnique);
			firstNode += size;
		}

		// Some versions of CyCL can't create empty buffers
		int edgesSize = Math.max(1, numNeighbors);
		edges = Arrays.copyOf(neighbors, edgesSize);
		edgeCoeffs = Arrays.copyOf(coeffs, edgesSize);
		edgeLengths = Arrays.copyOf(lengths, edgesSize);

		numEdgesUnique = numUnique;
		numEdgesUniquePadded = nextMultipleOf(numUnique, PADDING);
		int uniqueSize = Math.max(1, numEdgesUniquePadded);
		edgeUniqueSources = Arrays.copyOf(uniqueSources, uniqueSize);
		edgeUniqueTargets = Arrays.copyOf(uniqueTargets, uniqueSize);
		edgeMass = new float[uniqueSize];
		Arrays.fill(edgeMass, 0, numUnique, mass);
	}

	/** Sorts part of an array of edges by neighbor, and counts the different neighbors */
	private static int countNeighbors(long[] nodeEdges, int start, int end) 
	{
		Arrays.sort(nodeEdges, start, end);
		int count = 0;
		for (int i = start; i < end; i++)
			if (i == start || (int)(nodeEdges[i] >> 32) != (int)(nodeEdges[i - 1] >> 32))
				count++;
		return count;
	}

	/** Whether the kernels can assume that all of the nodes affect each other */
	boolean isSingleComponent() 
	{
		return components.size() == 1;
	}

	/** Copies the positions in this graph to the components */
	void updateComponents() 
	{
		for (int c = 0; c < nodeIndices.length; c++) 
		{
			Component component = components.get(c);
			for (int i = 0; i < component.size(); i++) 
			{
				component.x[i] = nodePosX[nodeIndices[c][i]];
				component.y[i] = nodePosY[nodeIndices[c][i]];
			}
		}
	}

	static int nextMultipleOf(int n, int multipleOf) 
	{
		return Math.addExact(n, multipleOf - 1) / multipleOf * multipleOf;
	}
}
