package org.cytoscape.opencl.layout;

import java.util.ArrayList;
import java.util.List;
import java.util.function.BooleanSupplier;
import java.util.function.DoubleConsumer;

import org.cytoscape.cycl.CyCLBuffer;
import org.cytoscape.cycl.CyCLDevice;
import org.cytoscape.cycl.CyCLDevice.DeviceTypes;
import org.cytoscape.cycl.CyCLLocalSize;
import org.cytoscape.cycl.CyCLProgram;

/** Moves the nodes of a {@link LayoutGraph} using an OpenCL device */
class Simulation implements AutoCloseable
{
	// CyCL keeps programs until Cytoscape exits, so this needs to change if the kernels do, in case the app is updated
	private static final String PROGRAM_NAME = "PrefuseLayout 3.10.2";

	private static final String[] KERNEL_NAMES = {
		"Init",
		"CalcForcesGravity",
		"CalcForcesGravityComponents",
		"PrepareEdgeRepulsion",
		"CalcForcesEdgeRepulsion",
		"CalcForcesEdgeRepulsionComponents",
		"CalcForcesSpringDrag",
		"IntegrateRK0",
		"IntegrateRK1",
		"IntegrateRK2",
		"IntegrateRK3"
	};

	private final CyCLDevice device;
	private final CyCLProgram program;
	private final boolean isGPU;
	private final int blockSize;
	private final LayoutGraph graph;
	private final List<CyCLBuffer> buffers = new ArrayList<>();

	// Node data
	private CyCLBuffer bufferNodePosX;
	private CyCLBuffer bufferNodePosY;
	private CyCLBuffer bufferNodeMass;
	private CyCLBuffer bufferComponentStart;
	private CyCLBuffer bufferComponentEnd;

	// Edge data for spring forces
	private CyCLBuffer bufferEdges;
	private CyCLBuffer bufferEdgeCoeffs;
	private CyCLBuffer bufferEdgeLengths;
	private CyCLBuffer bufferEdgeOffsets;
	private CyCLBuffer bufferEdgeCounts;

	// Edge data for repulsive edges
	private CyCLBuffer bufferEdgeUniqueSources;
	private CyCLBuffer bufferEdgeUniqueTargets;
	private CyCLBuffer bufferEdgeStartX;
	private CyCLBuffer bufferEdgeStartY;
	private CyCLBuffer bufferEdgeTangentX;
	private CyCLBuffer bufferEdgeTangentY;
	private CyCLBuffer bufferEdgeCurrentLength;
	private CyCLBuffer bufferEdgeMass;
	private CyCLBuffer bufferComponentEdgeStart;
	private CyCLBuffer bufferComponentEdgeEnd;

	private CyCLBuffer bufferForce;
	private CyCLBuffer bufferVelocity;
	private CyCLBuffer bufferNodeK;
	private CyCLBuffer bufferNodeL;

	static CyCLProgram getProgram(CyCLDevice device) 
	{
		CyCLProgram program = device.addProgram(PROGRAM_NAME, Simulation.class.getResource("/LayoutKernels.cl"), KERNEL_NAMES, null, false);
		if (program == null)
			throw new IllegalStateException("The OpenCL program couldn't be compiled.");
		return program;
	}

	Simulation(CyCLDevice device, LayoutGraph graph, boolean useEdgeRepulsion) 
	{
		this.device = device;
		this.graph = graph;
		program = getProgram(device);
		isGPU = device.getType() == DeviceTypes.GPU;
		blockSize = (int)device.getBestBlockSize();

		try 
		{
			createBuffers(useEdgeRepulsion && graph.numEdgesUnique > 0);
		} 
		catch (RuntimeException | Error e) 
		{
			close();
			throw e;
		}
	}

	private void createBuffers(boolean useEdgeRepulsion) 
	{
		bufferNodePosX = add(device.createBuffer(graph.nodePosX));
		bufferNodePosY = add(device.createBuffer(graph.nodePosY));
		bufferNodeMass = add(device.createBuffer(graph.nodeMass));
		if (!graph.isSingleComponent()) 
		{
			bufferComponentStart = add(device.createBuffer(graph.componentStart));
			bufferComponentEnd = add(device.createBuffer(graph.componentEnd));
		}

		bufferEdges = add(device.createBuffer(graph.edges));
		bufferEdgeCoeffs = add(device.createBuffer(graph.edgeCoeffs));
		bufferEdgeLengths = add(device.createBuffer(graph.edgeLengths));
		bufferEdgeOffsets = add(device.createBuffer(graph.edgeOffsets));
		bufferEdgeCounts = add(device.createBuffer(graph.edgeCounts));

		if (useEdgeRepulsion) 
		{
			bufferEdgeUniqueSources = add(device.createBuffer(graph.edgeUniqueSources));
			bufferEdgeUniqueTargets = add(device.createBuffer(graph.edgeUniqueTargets));
			bufferEdgeMass = add(device.createBuffer(graph.edgeMass));
			// These are initialized with edgeMass because the padding needs to be 0
			bufferEdgeStartX = add(device.createBuffer(graph.edgeMass));
			bufferEdgeStartY = add(device.createBuffer(graph.edgeMass));
			bufferEdgeTangentX = add(device.createBuffer(graph.edgeMass));
			bufferEdgeTangentY = add(device.createBuffer(graph.edgeMass));
			bufferEdgeCurrentLength = add(device.createBuffer(graph.edgeMass));
			bufferComponentEdgeStart = add(device.createBuffer(graph.componentEdgeStart));
			bufferComponentEdgeEnd = add(device.createBuffer(graph.componentEdgeEnd));
		}

		bufferForce = add(device.createBuffer(float.class, graph.numNodesPadded * 2));
		bufferVelocity = add(device.createBuffer(float.class, graph.numNodes * 2));
		bufferNodeK = add(device.createBuffer(float.class, graph.numNodes * 8));
		bufferNodeL = add(device.createBuffer(float.class, graph.numNodes * 6));
	}

	private CyCLBuffer add(CyCLBuffer buffer) 
	{
		buffers.add(buffer);
		return buffer;
	}

	/** Releases all of the device's memory */
	@Override
	public void close() 
	{
		for (CyCLBuffer buffer: buffers)
			buffer.free();
		buffers.clear();
	}

	/**
	 * Performs the simulation, and updates the graph's positions unless it's cancelled.
	 * @param progress Given the number of iterations that have finished
	 * @return false if it was cancelled
	 */
	boolean run(int numIterations, int numIterationsEdgeRepulsive, BooleanSupplier isCancelled, DoubleConsumer progress) 
	{
		resetVelocity();
		float timestep = 1000f;
		for (int i = 0; i < numIterations; i++) 
		{
			if (isCancelled.getAsBoolean())
				return false;
			// Gradually decrease time step as simulation converges
			timestep *= 1f - (float)i / (float)numIterations;
			advance(timestep + 50f, false);
			progress.accept(i + 1);
		}

		if (bufferEdgeMass != null) 
		{
			resetVelocity();
			for (int i = 0; i < numIterationsEdgeRepulsive; i++) 
			{
				if (isCancelled.getAsBoolean())
					return false;
				advance(0.25f, true);
				progress.accept(numIterations + i + 1);
			}
		}

		bufferNodePosX.getFromDevice(graph.nodePosX);
		bufferNodePosY.getFromDevice(graph.nodePosY);
		for (int i = 0; i < graph.numNodes; i++)
			if (!Float.isFinite(graph.nodePosX[i]) || !Float.isFinite(graph.nodePosY[i]))
				throw new ArithmeticException("The simulation didn't give valid positions. Try using different settings.");
		return true;
	}

	private void resetVelocity() 
	{
		program.getKernel("Init").execute(new long[] { graph.numNodes }, null, bufferVelocity, graph.numNodes);
	}

	/**
	 * Advances the simulation state by the given amount of time 
	 * using a Runge-Kutta 4th order integration scheme.
	 * @param timestep Amount of virtual time to be simulated in this step.
	 */
	private void advance(float timestep, boolean doEdgeRepulsion) 
	{
		long[] dimsLocal = { blockSize };
		long[] dimsGlobal = { LayoutGraph.nextMultipleOf(graph.numNodes, blockSize) };

		calculateForces(doEdgeRepulsion);
		program.getKernel("IntegrateRK0").execute(dimsGlobal, dimsLocal, 
				bufferNodePosX, bufferNodePosY, bufferNodeMass, 
				bufferNodeK, bufferNodeL, bufferVelocity, bufferForce,
				timestep, graph.numNodes);

		for (int i = 1; i <= 3; i++) 
		{
			calculateForces(doEdgeRepulsion);
			program.getKernel("IntegrateRK" + i).execute(dimsGlobal, dimsLocal,
					bufferNodePosX, bufferNodePosY, bufferNodeMass,
					bufferNodeK, bufferNodeL, bufferVelocity, bufferForce,
					1.0f, timestep, graph.numNodes);
		}
	}

	/** Calculates all forces for the current state of the simulation and stores them for integration. */
	private void calculateForces(boolean doEdgeRepulsion) 
	{
		long[] dimsLocal = { blockSize };
		long[] dimsGlobal = { LayoutGraph.nextMultipleOf(graph.numNodes, blockSize) };

		if (!graph.isSingleComponent())
			program.getKernel("CalcForcesGravityComponents").execute(dimsGlobal, dimsLocal,
					bufferNodePosX, bufferNodePosY, bufferNodeMass,
					bufferComponentStart, bufferComponentEnd,
					bufferForce,
					graph.numNodes);
		else if (isGPU)
			program.getKernel("CalcForcesGravity").execute(dimsGlobal, dimsLocal,
					localFloats(), localFloats(), localFloats(),
					bufferNodePosX, bufferNodePosY, bufferNodeMass,
					bufferForce,
					graph.numNodes, graph.numNodesPadded);
		else // This handles two nodes at a time
			program.getKernel("CalcForcesGravity").execute(new long[] { graph.numNodesPadded / 2 }, new long[] { 1 },
					bufferNodePosX, bufferNodePosY, bufferNodeMass,
					bufferForce,
					graph.numNodesPadded / 2);

		if (doEdgeRepulsion) 
		{
			program.getKernel("PrepareEdgeRepulsion").execute(
					new long[] { LayoutGraph.nextMultipleOf(graph.numEdgesUnique, blockSize) }, dimsLocal,
					bufferNodePosX, bufferNodePosY,
					bufferEdgeUniqueSources, bufferEdgeUniqueTargets,
					bufferEdgeStartX, bufferEdgeStartY,
					bufferEdgeTangentX, bufferEdgeTangentY,
					bufferEdgeCurrentLength,
					graph.numEdgesUnique);

			if (graph.isSingleComponent() && isGPU)
				program.getKernel("CalcForcesEdgeRepulsion").execute(dimsGlobal, dimsLocal,
						localFloats(), localFloats(), // position
						localFloats(), localFloats(), // tangent
						localFloats(),                // length
						localFloats(), localFloats(), // mass
						bufferNodePosX, bufferNodePosY, bufferNodeMass,
						bufferEdgeStartX, bufferEdgeStartY,
						bufferEdgeTangentX, bufferEdgeTangentY,
						bufferEdgeCurrentLength, 
						bufferEdgeMass, bufferEdgeMass,
						bufferForce,
						graph.numNodes, graph.numEdgesUniquePadded);
			else
				program.getKernel("CalcForcesEdgeRepulsionComponents").execute(dimsGlobal, dimsLocal,
						bufferNodePosX, bufferNodePosY, bufferNodeMass,
						bufferEdgeStartX, bufferEdgeStartY,
						bufferEdgeTangentX, bufferEdgeTangentY,
						bufferEdgeCurrentLength, 
						bufferEdgeMass, bufferEdgeMass,
						bufferComponentEdgeStart, bufferComponentEdgeEnd,
						bufferForce,
						graph.numNodes);
		}

		if (isGPU) 
		{
			// Each node uses 16 threads
			int nodesPerGroup = blockSize / 16;
			program.getKernel("CalcForcesSpringDrag").execute(
					new long[] { 16, LayoutGraph.nextMultipleOf(graph.numNodes, nodesPerGroup) }, new long[] { 16, nodesPerGroup },
					device.createLocalSize(16 * nodesPerGroup * 2 * 4),
					bufferNodePosX, bufferNodePosY, 
					bufferEdges, bufferEdgeOffsets, bufferEdgeCounts,
					bufferEdgeCoeffs, bufferEdgeLengths, 
					bufferVelocity, bufferForce, 
					graph.numNodes);
		} 
		else
			program.getKernel("CalcForcesSpringDrag").execute(new long[] { graph.numNodes }, new long[] { 1 },
					bufferNodePosX, bufferNodePosY, 
					bufferEdges, bufferEdgeOffsets, bufferEdgeCounts,
					bufferEdgeCoeffs, bufferEdgeLengths, 
					bufferVelocity, bufferForce, 
					graph.numNodes);
	}

	/** Local memory for one float for each thread in a block */
	private CyCLLocalSize localFloats() 
	{
		return device.createLocalSize(blockSize * 4L);
	}
}
