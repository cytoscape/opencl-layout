package org.cytoscape.opencl.layout;

import static org.junit.Assert.*;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import org.cytoscape.opencl.layout.LayoutGraph.Component;
import org.junit.Test;

public class LayoutGraphTest {
	private static final float MASS = 3f, COEFFICIENT = 0.5f, LENGTH = 50f;

	/** Nodes are at (first + i, -i) */
	private static Component component(int size, int first, int[] sources, int[] targets, float... lengths) {
		float[] x = new float[size], y = new float[size];
		for (int i = 0; i < size; i++) {
			x[i] = first + i;
			y[i] = -i;
		}
		return new Component(x, y, sources, targets, lengths);
	}

	private static LayoutGraph graph(Component... components) {
		return new LayoutGraph(List.of(components), MASS, COEFFICIENT, LENGTH);
	}

	private static int find(LayoutGraph graph, float x) {
		for (int i = 0; i < graph.numNodes; i++)
			if (graph.nodePosX[i] == x) return i;
		throw new AssertionError("No node at " + x);
	}

	/** The edge from one node to another, by their x positions, or -1 */
	private static int findEdge(LayoutGraph graph, float from, float to) {
		int node = find(graph, from), result = -1;
		for (int e = graph.edgeOffsets[node]; e < graph.edgeOffsets[node] + graph.edgeCounts[node]; e++)
			if (graph.edges[e] == find(graph, to)) {
				assertEquals("The neighbor is repeated", -1, result);
				result = e;
			}
		return result;
	}

	@Test
	public void testEdges() {
		// Two edges between 0 and 1 in different directions, 1-2, and a self edge 
		LayoutGraph graph = graph(component(4, 0, new int[] {0, 1, 1, 2}, new int[] {1, 0, 2, 2}, 10, 30, 70, 5));
		assertTrue(graph.isSingleComponent());
		assertEquals(4, graph.numNodes);
		assertEquals(LayoutGraph.PADDING, graph.nodePosX.length);
		for (float[] nodes: new float[][] {{0, 1}, {1, 0}}) {
			int e = findEdge(graph, nodes[0], nodes[1]);
			assertEquals(20f, graph.edgeLengths[e], 1e-5f);
			assertEquals(2 * COEFFICIENT, graph.edgeCoeffs[e], 1e-5f);
		}
		assertEquals(70f, graph.edgeLengths[findEdge(graph, 2, 1)], 1e-5f);
		assertEquals(COEFFICIENT, graph.edgeCoeffs[findEdge(graph, 2, 1)], 1e-5f);
		assertEquals(1, graph.edgeCounts[find(graph, 2)]);
		assertEquals(0, graph.edgeCounts[find(graph, 3)]);

		assertEquals(2, graph.numEdgesUnique);
		for (int i = 0; i < LayoutGraph.PADDING; i++) {
			assertEquals(i < 4 ? MASS : 0f, graph.nodeMass[i], 0f);
			assertEquals(i < 2 ? MASS : 0f, graph.edgeMass[i], 0f);
		}
	}

	/** A weight of 0 gives an infinite length */
	@Test
	public void testInvalidLengths() {
		LayoutGraph graph = graph(component(3, 0, new int[] {0, 1}, new int[] {1, 2}, Float.POSITIVE_INFINITY, Float.NaN));
		assertEquals(LENGTH, graph.edgeLengths[findEdge(graph, 0, 1)], 0f);
		assertEquals(LENGTH, graph.edgeLengths[findEdge(graph, 2, 1)], 0f);
	}

	@Test
	public void testNoEdges() {
		LayoutGraph graph = graph(component(2, 0, new int[0], new int[0]));
		assertEquals(0, graph.numEdgesUnique);
		assertEquals(1, graph.edges.length); // Some versions of CyCL can't create empty buffers
		assertEquals(1, graph.edgeUniqueSources.length);
	}

	@Test
	public void testSeveralComponents() {
		Component a = component(3, 0, new int[] {0, 1}, new int[] {1, 2}, 1, 2);
		Component b = component(20, 100, new int[] {5}, new int[] {6}, 3);
		Component c = component(2, 200, new int[] {0}, new int[] {1}, 4);
		LayoutGraph graph = graph(a, b, c);
		assertFalse(graph.isSingleComponent());
		assertEquals(25, graph.numNodes);
		assertEquals(32, graph.numNodesPadded);
		assertEquals(4, graph.numEdgesUnique);
		assertEquals(3f, graph.edgeLengths[findEdge(graph, 106, 105)], 0f);

		for (int i = 0; i < graph.numNodes; i++) {
			int component = (int)graph.nodePosX[i] / 100;
			// All of the nodes in the range are in the same component, and it's the right size
			assertEquals(new int[] {3, 20, 2}[component], graph.componentEnd[i] - graph.componentStart[i]);
			assertTrue(i >= graph.componentStart[i] && i < graph.componentEnd[i]);
			for (int j = graph.componentStart[i]; j < graph.componentEnd[i]; j++)
				assertEquals(component, (int)graph.nodePosX[j] / 100);

			assertEquals(new int[] {2, 1, 1}[component], graph.componentEdgeEnd[i] - graph.componentEdgeStart[i]);
			for (int e = graph.componentEdgeStart[i]; e < graph.componentEdgeEnd[i]; e++) {
				assertEquals(component, (int)graph.nodePosX[graph.edgeUniqueSources[e]] / 100);
				assertEquals(component, (int)graph.nodePosX[graph.edgeUniqueTargets[e]] / 100);
			}
		}

		// The result goes to the same nodes
		for (int i = 0; i < graph.numNodes; i++) graph.nodePosY[i] = graph.nodePosX[i] + 1000;
		graph.updateComponents();
		for (Component component: List.of(a, b, c))
			for (int i = 0; i < component.size(); i++) assertEquals(component.x[i] + 1000, component.y[i], 0f);
		assertEquals(105f, b.x[5], 0f);
	}

	@Test
	public void testSeparateNodes() {
		float nan = Float.NaN;
		Component component = new Component(new float[] {500, 500, 500, nan, 502}, new float[] {-0f, 0f, 0f, 1, nan}, 
				new int[0], new int[0], new float[0]);
		component.separateNodes(new Random(1));
		assertEquals(500f, component.x[0], 0f);
		Set<List<Float>> positions = new HashSet<>();
		for (int i = 0; i < component.size(); i++) {
			assertEquals(500f, component.x[i], 5f);
			assertEquals(0f, component.y[i], 5f);
			positions.add(List.of(component.x[i], component.y[i]));
		}
		assertEquals(5, positions.size());

		// Others don't move
		component = component(3, 7, new int[0], new int[0]);
		component.separateNodes(new Random(1));
		assertArrayEquals(new float[] {7, 8, 9}, component.x, 0f);
		assertArrayEquals(new float[] {0, -1, -2}, component.y, 0f);

		// None are valid, or they can't be separated
		component = new Component(new float[] {nan, 1e30f, 1e30f}, new float[] {nan, 1e30f, 1e30f}, new int[0], new int[0], new float[0]);
		component.separateNodes(new Random(1));
		assertTrue(Float.isFinite(component.x[0]));
	}

	@Test
	public void testCombine() {
		List<Component> components = new ArrayList<>();
		for (int size: new int[] {3, 5000, 4, 2000, 2001}) components.add(component(size, 0, new int[0], new int[0]));
		List<List<Component>> groups = CLLayoutTask.combine(components);
		assertEquals(3, groups.size());
		assertEquals(List.of(components.get(0), components.get(2), components.get(3)), groups.get(0));
		assertEquals(List.of(components.get(1)), groups.get(1));
		assertEquals(List.of(components.get(4)), groups.get(2));

		components.clear();
		for (int i = 0; i < 101; i++) components.add(component(2000, 0, new int[0], new int[0]));
		groups = CLLayoutTask.combine(components);
		assertEquals(2, groups.size());
		assertEquals(100, groups.get(0).size());
		assertTrue(CLLayoutTask.combine(List.of()).isEmpty());
	}
}
