# Robotic course, XXXX, 20YY

This repository contains the exercices for the robotics class at XXXX, 20YY.
The exercices are organized by notebook. Each notebook corresponds to one chapter of the class.
The notebooks are in Python and based on the software [Pinocchio](https://github.com/stack-of-tasks/pinocchio).

## Content

Version 0.2.0, based on Pinocchio 4.1.

| Notebook | Topic |
|---|---|
| `0_introduction_to_numerical_robotics` | First steps with Pinocchio: collision-free reaching by optimization |
| `1_geometry` | Forward and inverse geometry: 2D robot by hand, 3D, floating and parallel robots |
| `2_differential_IK` | Jacobians and differential inverse kinematics, multi-task control |
| `3_simulation` | Contact simulation: PGS and CCP solvers |
| `4_RRT` | Sampling-based motion planning: RRT, Bi-RRT |
| `5_optim_and_ocp` | Optimization and optimal control: shooting, adjoint, iLQR, MPC |
| `6_reinforcement_learning` | Reinforcement learning with PPO |
| `A_pinocchio_cheat_notebook`, `B_quaternions`, `C_scipy_optimizers` | Appendices |

Each `X_name.ipynb` has a copy `X_name_solutions.ipynb` with the solutions.

## Getting started

### Clone this repository

Using Git via SSH:

```bash
git clone git@github.com:ymontmarin/XXXX_20YY_tps_robotic.git
```

Or via HTTPS:

```bash
git clone https://github.com/ymontmarin/XXXX_20YY_tps_robotic.git
```

### Install miniconda

- Linux: https://docs.conda.io/en/latest/miniconda.html
- macOS: https://docs.conda.io/en/latest/miniconda.html
- Windows: https://www.anaconda.com/download/

Only a little snippet is applied to your home .bashrc, everything else will be segmented!

### Run a notebook

- Go to your local copy of the repository.
- Open a terminal.
- Create the conda environment:

```bash
conda env create -f robotics_course_env.yml
```

From there on, to work on a tutorial notebook, you only need to activate the environment:

```bash
conda activate robotics_course
```

Then launch the notebook with:

```bash
jupyter-lab
```

The notebook will be accessible from your web browser at [localhost:8888](http://localhost:8888).

Meshcat visualisation can be access in full page in `localhost:700N/static/` where N denotes the Nth meshcat instance created with the running kernel.

## Updating the notebooks

If the repository changes (for instance when new tutorials are pushed) you will need to update your local copy of it by "pulling" from the repository. To do so, go to the directory containing the tutorials and run:

```
git pull
```
