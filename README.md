[![CPU GCC](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_gcc.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_gcc.yml)
[![CPU Clang](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_clang.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_clang.yml)
[![CUDA](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_cuda.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_cuda.yml)
[![HIP](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_hip.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/onika/actions/workflows/cmake_hip.yml)
[![Python API](https://github.com/Collab4exaNBody/onika/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/onika/actions/workflows/python.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

# Onika

![](doc/logo.png)

Onika (Object Network Interface for Knit Applications), is a component based HPC software platform to build numerical simulation codes.

## Documentation

Onika is the foundation for the exaNBody particle simulation platform but is not bound to N-Body problems nor other domain specific simulation code.
Existing applications based on its building blocks include Molecular Dynamics, particle based fluid simulations using methods such as Smooth Particle Hydrodynamics (SPH) or rigid body simulations using methods such as Discrete Element Method (DEM).
It uses industry grade standards and widely adopted technologies such as CMake and C++20 for development and build, YAML for user input files, MPI and OpenMP for parallel programming, Cuda and HIP for GPU acceleration.

The documentation is available here: https://collab4exanbody.github.io/doc_onika/

## Quick start

Onika needs CMake ≥ 3.26, a C++20 compiler with OpenMP, MPI and yaml-cpp:

```bash
cmake -S onika -B build-onika -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$PWD/install-onika
cmake --build build-onika -j 8 --target install
./install-onika/bin/onikarun /dev/null    # check the installation
```

GPU (CUDA/HIP), macOS and Spack builds are described in the
[installation guide](https://collab4exanbody.github.io/doc_onika/getting-started/installation.html).
More build recipes for specific machines are in `doc/build-examples.txt`.

## Citation

To cite `onika`, please use:

```
@inproceedings{carrard2023exanbody,
  title={ExaNBody: a HPC framework for N-Body applications},
  author={Carrard, Thierry and Prat, Rapha{\"e}l and Latu, Guillaume and Babilotte, Killian and Lafourcade, Paul and Amarsid, Lhassan and Soulard, Laurent},
  booktitle={European Conference on Parallel Processing},
  pages={342-354},
  year = {2024},
  isbn = {978-3-031-50683-3},
  publisher = {Springer-Verlag},
  address = {Berlin, Heidelberg},
  url = {https://doi.org/10.1007/978-3-031-50684-0_27},
  doi = {10.1007/978-3-031-50684-0_27}
}
```
