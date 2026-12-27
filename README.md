# MPC Pick-and-Place for a Mobile Manipulator

Albert is a robot on wheels with a 7-joint arm. In a simulated bar it picks up a bottle, drives it across the room and puts it down on another table.

<p align="center">
  <img src="media/delivery.gif" width="800"
       alt="The robot picks up a bottle, drives through the bar and puts it on another table">
</p>

The bar has seven places for a bottle, which makes 42 different trips. With RRT\* and model predictive control (MPC) the robot delivers the bottle on all 42. With MPC alone it manages 31.

Videos: [pick and place](https://youtu.be/gMZc4qK0IB0) · [people walking around](https://youtu.be/tc6glKit_Fk) · [project presentation](https://www.youtube.com/watch?v=8MRPteQAve4). There is also a [report (PDF)](docs/report.pdf).

## How it works

A planner first searches the whole room for a path, and the MPC follows it.

### Planning

RRT grows a tree from the robot until it touches the goal and takes the first path it finds. RRT\* keeps going: every new point can become a better connection for its neighbours, so the path gets shorter the longer it runs. PRM scatters points over the room once and connects them, then every trip is a search on that map.

<p align="center">
  <img src="results/planners.png" width="800"
       alt="PRM roadmap, RRT tree and RRT* tree with the path each one finds">
</p>

### Driving

At every step the MPC predicts where the robot will be and picks the speed and turn rate that follow the path best. The wheels of Albert sit behind its centre, so when it turns, the front swings out. The model includes this.

Furniture is described as circles. Getting closer to them than 35 cm costs a lot, but it is not forbidden. For people the MPC assumes that they keep walking at the same speed and in the same direction, and keeps away from where they will be.

The arm has its own MPC, which plans the joint accelerations within the limits of the seven joints. Both are written with CasADi and solved with IPOPT, in [`mpc.py`](albert/mpc.py). The planners are in [`planners.py`](albert/planners.py) and the order of the whole delivery is in [`task.py`](albert/task.py).

## Results

We ran the same 42 trips with MPC alone and with each planner:

| | Delivered | Trips that touched something | Planning time | Driven |
|---|--:|--:|--:|--:|
| MPC alone | 31 | 25 | | 5.3 m |
| PRM + MPC | 41 | 2 | 0.51 s | 4.9 m |
| RRT + MPC | 40 | 1 | 0.05 s | 4.9 m |
| **RRT\* + MPC** | **42** | 1 | 2.29 s | 4.9 m |

A delivery counts when the bottle stands upright within 10 cm of its target. Planning time and distance are averages over the 30 trips that all four methods completed. The report has the numbers of an earlier version; these come from the code in this repository and are in [`benchmark.csv`](results/benchmark.csv).

On its own the MPC looks 3 seconds ahead. Below it has to come out from behind the counter, and the way out first leads away from the goal, so it gets stuck (grey line).

<p align="center">
  <img src="results/driven_paths.png" width="560"
       alt="Paths driven by the base with MPC alone and with each planner">
</p>

With three people walking through the bar, 7 or 8 of 10 deliveries arrive.

<p align="center">
  <img src="media/people.gif" width="800"
       alt="The robot delivers the bottle while three people walk around the bar">
</p>

## My contribution

I formulated the MPC, including how it keeps away from furniture and people, and wrote the RRT and RRT\* planners. We were a team of four.

## Repository structure

```text
albert/            the Python package
  planners.py      PRM, RRT, RRT* and path utilities
  mpc.py           MPC for the base and for the arm
  task.py          the delivery sequence
  sim.py           PyBullet world and robot
  bar.py           layout of the bar
  camera.py        follow camera that records GIFs
scripts/           run one delivery, run the benchmark, draw the figures
models/            furniture and bottle meshes
results/           benchmark data and figures
media/             the two animations
tests/             planner, MPC and end-to-end tests
docs/report.pdf    project report
```

## Setup and run

Linux and Python 3.10 to 3.12. PyBullet may need a few minutes to compile.

```bash
git clone https://github.com/francescomarani/albert-mobile-manipulator
cd albert-mobile-manipulator
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/run.py --planner rrt_star --gui     # watch a delivery
python scripts/run.py --planner prm --people 3     # with people, without a window
python scripts/benchmark.py --out my_benchmark.csv # all trips, about an hour
python scripts/figures.py                          # draw the figures again
pytest
```

`python scripts/run.py --help` lists the bottle places and the other options.

## Team

Javier Gil, Francesco Marani, Núria Seguí and Simone Utili. TU Delft, MSc Robotics, 2025/26.

The robot model comes from [robotmodels](https://github.com/maxspahn/robotmodels) by Max Spahn, and the simulation started from his [gym_envs_urdf](https://github.com/maxspahn/gym_envs_urdf). Physics and pictures are by [PyBullet](https://pybullet.org/).
