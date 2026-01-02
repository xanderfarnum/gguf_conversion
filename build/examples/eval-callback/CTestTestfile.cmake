# CMake generated Testfile for 
# Source directory: /Users/alexanderfarnum/Documents/code/llama.cpp/examples/eval-callback
# Build directory: /Users/alexanderfarnum/Documents/code/gguf_conversion/build/examples/eval-callback
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test-eval-callback "/Users/alexanderfarnum/Documents/code/gguf_conversion/build/bin/llama-eval-callback" "--hf-repo" "ggml-org/models" "--hf-file" "tinyllamas/stories260K.gguf" "--model" "stories260K.gguf" "--prompt" "hello" "--seed" "42" "-ngl" "0")
set_tests_properties(test-eval-callback PROPERTIES  LABELS "eval-callback;curl" _BACKTRACE_TRIPLES "/Users/alexanderfarnum/Documents/code/llama.cpp/examples/eval-callback/CMakeLists.txt;9;add_test;/Users/alexanderfarnum/Documents/code/llama.cpp/examples/eval-callback/CMakeLists.txt;0;")
