Llamacpp installation

* Clone Repo
`git clone https://github.com/ggerganov/llama.cpp`
`cd llama.cpp`

* Install CMake
`brew install cmake`

* Build C/C++ Binaries
`mkdir build`
`cd build`
`cmake .. -DLLAMA_METAL=ON`
`cmake --build . --config Release`

* Build Python Bindings
CPU: `pip install llama-cpp-python`
GPU (Mac): `CMAKE_ARGS="-DLLAMA_METAL=ON" pip install llama-cpp-python --force-reinstall --no-cache-dir`


Must be run with Llamacpp environnment (python 3.11)

## Setup
  - HuggingFace models
    * Can `pip install "huggingface_hub[cli]"`
    * Download gguf of interest
      * `hf download Qwen/Qwen2.5-7B-Instruct-GGUF --include "qwen2.5-7b-instruct-q5_k_m*.gguf" --local-dir .`
    * Merge split files (if necessary)
      * `cat qwen2.5-7b-instruct-q5_k_m-00001-of-00002.gguf qwen2.5-7b-instruct-q5_k_m-00001-of-00002.gguf > qwen2.5-7b-instruct-q5_k_m.gguf`



conda create -n llamacpp python=3.11 -y
conda activate llamacpp
# only install essential build deps
conda install -y cmake ninja pip setuptools wheel

# point pip / CMake to system clang (not conda clang)
export CC=/usr/bin/clang
export CXX=/usr/bin/clang++

# install llama-cpp-python with Metal support
CMAKE_ARGS="-DLLAMA_METAL=ON" pip install --force-reinstall --no-cache-dir llama-cpp-python