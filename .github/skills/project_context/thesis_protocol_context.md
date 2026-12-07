# Thesis Project: Context Document

## 1. Introduction

Robotic manipulation aims for a robot to pick up and move objects in its environment with as little human intervention as possible. One way to achieve this is through vision-language-action (VLA) models, which receive an image of the scene and a written instruction, such as "pick up the red cup", and generate the robot's motions. For a grasp to succeed, the model must know not only where the object is but also what shape it has. This requirement becomes more demanding when the robot observes the scene with a single camera, because it only captures the visible part of each object.

In this protocol I propose to study a compact way of describing object geometry to guide these models: superquadrics. These are geometric shapes defined by a small set of parameters that can represent anything from boxes and cylinders to curved objects or objects that narrow toward one end. The research will focus on grasping objects on a table with a Franka Emika robot, first in simulation and then on the physical robot. I will compare a VLA model without geometric information against two versions of the same model: one that receives rigid superquadrics and another that receives deformable superquadrics.

## 2. Problem Statement

VLA models allow a robot manipulator to execute natural-language instructions based on what it observes through its cameras. However, most of these models process 2D images and lack an explicit description of the three-dimensional shape of objects, which limits their spatial awareness. Alternatives that add 3D information, such as depth maps or point clouds, describe only the surface the camera can see. With a single camera, the hidden part of the object carries no information.

Superquadrics summarize the shape of an object in a few dozen parameters and also describe its unobserved part. Their deformable versions, with tapering and bending, additionally represent curved or asymmetric objects that rigid ones do not cover. Nevertheless, these primitives have been used in methods that compute grasps from geometry or in reconstruction tasks, not as input to a VLA policy. Consequently, it is unknown whether conditioning a single-view VLA policy on these parameters improves grasping for a Franka Emika robot with a parallel-jaw gripper, and what the deformable version contributes over the rigid one.

### Research question

*To what extent does conditioning a single-view VLA policy on deformable superquadric parameters increase the success rate in grasping tasks, compared with the base model and with a representation based only on rigid superquadrics?*

## 3. Hypothesis

Conditioning a single-view VLA policy on deformable superquadric parameters yields, in simulation, a higher grasp success rate than both the base model and the same policy conditioned on rigid superquadrics, in tabletop object grasping tasks executed by a Franka Emika robot with a parallel-jaw gripper.

### Variables

- **Independent variable:** type of geometric conditioning of the policy, with three levels:
  1. No primitives (base model).
  2. Rigid superquadrics: 11 parameters (3 size, 2 shape, 3 orientation, 3 position).
  3. Deformable superquadrics: 19 parameters (the 11 rigid ones, plus 2 tapering and 6 bending).
- **Dependent variable:** grasp success rate, defined depending on the grasping task: for lifting, the proportion of trials in which the robot lifts the object named in the instruction at least 10 cm and holds it for at least 3 s without dropping it. For pick-and-place: the proportion of trials in which the robot deposits the object named in the instruction to the objective also in the instruction with an error no more than 1 cm.

### Sample

Grasping trials in scenes with three to five objects on a table, with at least 30 trials per condition in simulation and 20 per condition on the physical robot. Each trial will be run with the three variants under the same initial conditions (object, pose and instruction), so that observations are paired.

## 4. Objectives

### General objective

To determine to what extent conditioning a single-view VLA policy on deformable superquadric parameters increases the success rate in grasping tasks, compared with the base model and with the same policy conditioned on rigid superquadrics, in order to establish whether a compact representation of object shape improves grasping for a robot manipulator that observes the scene with a single camera.

### Specific objectives

1. Evaluate how faithfully rigid and deformable superquadrics describe object shape from the partial point clouds of a single camera, to know the quality of the geometric information the policy will receive.
2. Establish a scheme that incorporates rigid or deformable superquadric parameters into the base VLA policy, to obtain three variants that differ only in the geometric representation they receive.
3. Compare the grasp success rate of the three variants in simulation, to determine the performance difference attributable to each geometric representation.
4. Contrast the success rate of the three variants on the physical robot with the one obtained in simulation, to identify whether the difference between representations is preserved when the policy is transferred to the real robot.

## 5. Methodology

- **Type of research:** explanatory, as it seeks to establish whether the geometric conditioning of the policy causes a change in grasp success rate.
- **Design:** experimental, laboratory-based. A single variable is manipulated (the geometric representation received by the policy), while all other training and evaluation factors are held fixed. The base model is the control condition, and each test scene is run with the three variants under the same initial conditions.
- **Method:** hypothetico-deductive. A measurable prediction is derived from the hypothesis (the deformable-superquadric variant reaches a higher success rate in simulation than the other two), tested against the experimental results, and validated on the physical robot.

The work is organized in six stages.

### Stage 1. Obtaining and evaluating the superquadrics (specific objective 1)

- Implement the perception module in Python.
- A fixed Intel RealSense D435 camera provides aligned 640 × 480 color and depth images.
- FastSAM segments the objects, and a RANSAC fit of the table plane discards the background, so that each object is represented by its partial point cloud.
- From these clouds, obtain two representations with SuperFlex: rigid superquadrics (11 parameters) and deformable superquadrics (19 parameters).
- Fidelity evaluation: apply both representations to the same frames of scenes 90 to 99 of GraspNet-1Billion captured with a RealSense camera. The dataset's reference meshes and poses allow computing Chamfer distance, F-score and radial error.
- **Done when:** these metrics are available for both representations.

### Stage 2. Preparing the simulation environment

- In NVIDIA Isaac Sim, create the base environment with the Franka Emika robot with a parallel-jaw gripper, a table, and a fixed virtual RGB-D camera with the same position and intrinsic parameters as the real camera.
- Place three to five objects per scene and, with fixed seeds, generate a set of test scenes, each defined by the objects, their poses and the instruction that indicates the object to grasp.
- The simulator records object height and holding time to apply the success criteria:
  - **Object-lifting tasks:** a minimum lift of 10 cm held for at least 3 s.
  - **Pick-and-place tasks:** visibly holding the object and carrying it to the target with an error no greater than a 3 cm radius.
- **Done when:** the Stage 1 module processes the virtual camera images and the environment evaluates the success criterion without manual intervention.

### Stage 3. Conditioning and training the policy (specific objective 2)

- Take DexGraspVLA as the base model and adapt it to a single camera and to the Franka Emika parallel-jaw gripper.
- Build three variants with the same architecture:
  1. Base, without geometric parameters.
  2. Receiving rigid superquadric parameters.
  3. Receiving deformable superquadric parameters.
- In variants 2 and 3, a multilayer perceptron encodes the parameter vector of each primitive and adds it to the conditioning information of the action-generation module.
- Pretrain the three variants by imitation learning on the same demonstration set. Its size will be defined while studying the base model; as a reference, the DexGraspVLA controller was trained on 2,094 successful grasping demonstrations in cluttered scenes with 36 objects.
- Then fine-tune the three variants by reinforcement learning with DPPO (Diffusion Policy Policy Optimization) in Isaac Sim, with the same reward function, number of training steps and seeds.
- **Done when:** the three variants have been trained with the same compute budget.

### Stage 4. Evaluation in simulation (specific objective 3)

- Run at least 30 trials per condition on the same test scenes. Each scene is run with the three variants from the same initial state.
- For each trial, record the outcome (success or failure), scene, object and instruction. For failures, also record the observed cause, classified into categories defined before the trials begin.
- These data are used to test the hypothesis.

### Stage 5. Validation on the physical robot (specific objective 4)

- Deploy the three variants on the laboratory's Franka Emika robot, with the D435 camera fixed and calibrated with respect to the robot base.
- Reproduce the scenes with a template of positions on the table and run 20 trials per condition.
- In each scene, randomize the execution order of the three variants, so that object wear or lighting changes do not favor any of them.
- Judge success with the same criterion as in simulation.
- Physical trials are limited to 20 per condition because each one requires rearranging the scene by hand, occupies laboratory equipment, and exposes the robot and objects to collisions.

### Stage 6. Results analysis

- For each variant, compute the success rate (proportion of successful trials), separately for simulation and the physical robot.
- In simulation, compare the deformable variant's rate with those of the base model and the rigid variant, expressing each difference in percentage points to answer to what extent performance changes.
- **Refutation criterion:** the hypothesis is considered refuted if, in simulation, the deformable variant does not exceed the success rate of the base model or that of the rigid variant.
- On the physical robot, compute the same differences and compare them with the simulation ones, to validate whether the advantage is preserved after transfer.
- Compare the failure causes recorded for each variant.
- Publish the code, test scenes and trial logs so that other groups can repeat the experiments.
