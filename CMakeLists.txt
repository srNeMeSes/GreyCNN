cmake_minimum_required(VERSION 3.16)
project(CNN_do_zero LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -O2: otimizações razoáveis sem comprometer muito o tempo de compilação.
# -Wall -Wextra: liga avisos que ajudam a pegar bugs sutis cedo -- muito
# valioso num projeto onde escrevemos loops manuais de matemática.
add_compile_options(-Wall -Wextra -O2)

# À medida que novas partes forem adicionadas (Conv2D.cpp, Dense.cpp,
# Dataset.cpp, Trainer.cpp...), basta incluir os novos arquivos .cpp aqui.
add_executable(cnn
    main.cpp
    Tensor.cpp
    Conv2D.cpp
    Dataset.cpp
    NeuralNetwork.cpp
    Trainer.cpp
)
