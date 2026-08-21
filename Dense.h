#pragma once

#include "Tensor.h"
#include "WeightInit.h"
#include <vector>
#include <cstddef>
#include <stdexcept>
#include <sstream>

// ============================================================================
//  CLASSE: Dense (camada totalmente conectada)
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  Depois que Conv2D + MaxPooling + Flatten reduzem a imagem a um vetor de
//  N números (características extraídas), a camada Dense é quem realmente
//  toma a "decisão": ela combina TODAS as N características para produzir
//  M saídas, cada uma podendo prestar atenção em qualquer combinação das N
//  entradas (por isso "totalmente conectada" -- fully connected). É a
//  camada Dense final, com M = 2 (gato, cachorro), que vai gerar os
//  "logits" que a Softmax converte em probabilidades.
//
//  FORWARD -- a matemática
//  --------------------------
//  Para um vetor de entrada x = (x_1, ..., x_n) e M neurônios de saída:
//
//      z_i = b_i + soma_j( W_{ij} * x_j )        para i = 1..M
//
//  W é uma matriz M x N de pesos aprendíveis (uma linha por neurônio de
//  saída, uma coluna por entrada); b é um vetor de M bias, um por neurônio
//  de saída. Repare que Dense NÃO aplica ativação nenhuma aqui -- ela só
//  devolve o vetor z ("pré-ativação", ou "logits" quando é a última
//  camada). A ativação (ReLU, Softmax...) é aplicada DEPOIS, de forma
//  separada, usando as funções de Activations.h. Essa separação de
//  responsabilidades é proposital: mantém Dense simples (só álgebra
//  linear) e reaproveita as mesmas funções de ativação em qualquer lugar
//  da rede que precise delas.
//
//  Reaproveitamos a classe Tensor para guardar W: como já vimos em
//  Tensor.h, "uma matriz é um tensor com channels=1" -- então os pesos
//  ficam guardados como um Tensor de forma (1, outputSize, inputSize).
//
//  ================================================================
//  BACKWARD -- a regra da cadeia, passo a passo (não vamos pular nada)
//  ================================================================
//
//  O objetivo do backward é responder a UMA pergunta, três vezes: "se eu
//  mudar ligeiramente [este número], o quanto a perda final L muda?" --
//  isso é exatamente o que uma derivada parcial mede. As três coisas que
//  precisamos saber o quanto afetam L são: cada peso W_{ij}, cada bias b_i,
//  e cada entrada x_j (esta última para continuar propagando o erro para
//  a camada ANTERIOR).
//
//  O PONTO DE PARTIDA: dL/dz (o "gradOutput" recebido pelo backward)
//  ----------------------------------------------------------------------
//  backward() não recebe a perda L diretamente -- ele recebe algo mais
//  útil: o vetor dL/dz_i, ou seja, "o quanto a perda muda para cada
//  unidade que z_i muda", JÁ CALCULADO pela camada seguinte (e já
//  multiplicado pela derivada de qualquer ativação aplicada em cima de z,
//  se houver -- veremos um exemplo concreto disso no teste desta parte,
//  conectando Dense -> ReLU -> Dense). Esse é o "gradiente que chega de
//  cima" -- chamamos de "upstream gradient". A regra da cadeia é
//  justamente o mecanismo que permite cada camada saber calcular sua
//  parte sem precisar entender a rede inteira: ela só precisa saber como
//  DELA MESMA depende a próxima camada.
//
//  PASSO 1: gradiente em relação aos PESOS (dL/dW_{ij})
//  ----------------------------------------------------------------------
//  Pela regra da cadeia: dL/dW_{ij} = (dL/dz_i) * (dz_i/dW_{ij}).
//  Olhando a fórmula do forward, z_i = b_i + W_{i1}x_1 + ... + W_{ij}x_j + ...,
//  a única parcela de z_i que contém W_{ij} é o termo W_{ij} * x_j. Logo:
//
//      dz_i/dW_{ij} = x_j
//
//  E portanto:
//
//      dL/dW_{ij} = (dL/dz_i) * x_j
//
//  Ou seja: o gradiente de CADA peso é "o quanto a saída daquele neurônio
//  precisa mudar" MULTIPLICADO por "o valor da entrada que esse peso
//  multiplicava". Faz sentido intuitivamente: se x_j era zero, esse peso
//  não teve NENHUMA influência na saída, então seu gradiente também é
//  zero (não há como culpá-lo ou premiá-lo por nada). Matricialmente,
//  isso é um PRODUTO EXTERNO (outer product) entre o vetor dL/dz (M
//  valores) e o vetor x (N valores), resultando numa matriz M x N -- a
//  mesma forma de W.
//
//  PASSO 2: gradiente em relação aos BIAS (dL/db_i)
//  ----------------------------------------------------------------------
//  dL/db_i = (dL/dz_i) * (dz_i/db_i). Como z_i = b_i + (resto), temos
//  dz_i/db_i = 1. Logo:
//
//      dL/db_i = dL/dz_i * 1 = dL/dz_i
//
//  O gradiente do bias é simplesmente uma cópia do gradiente que chegou
//  -- o bias "recebe" 100% da responsabilidade proporcional daquele
//  neurônio, sem nenhum fator de escala.
//
//  PASSO 3: gradiente em relação às ENTRADAS (dL/dx_j) -- o mais sutil
//  ----------------------------------------------------------------------
//  Este é diferente dos dois anteriores porque x_j NÃO afeta só um z_i --
//  ele afeta TODOS os M neurônios de saída ao mesmo tempo (cada neurônio
//  tem seu próprio peso W_{1j}, W_{2j}, ..., W_{Mj} multiplicando o MESMO
//  x_j). A regra da cadeia, quando uma variável influencia várias saídas,
//  manda SOMAR a contribuição de cada caminho:
//
//      dL/dx_j = soma_i [ (dL/dz_i) * (dz_i/dx_j) ] = soma_i [ (dL/dz_i) * W_{ij} ]
//
//  Matricialmente, isso é a matriz de pesos TRANSPOSTA multiplicando o
//  vetor dL/dz: dL/dx = W^T * dL/dz. É este vetor dL/dx que devolvemos --
//  ele vira o "gradOutput" que a camada ANTERIOR (Flatten, ou outra Dense)
//  vai usar no PRÓPRIO backward, continuando a corrente que dá nome à
//  "regra da cadeia" (chain rule): cada camada só entrega para a anterior
//  exatamente o que ela precisa para continuar, sem que ninguém precise
//  entender a rede inteira de uma vez.
//
//  ACUMULAÇÃO DE GRADIENTES E zeroGradients()
//  ----------------------------------------------------------------------
//  backward() SOMA (+=) a cada gradiente já acumulado em vez de
//  sobrescrever. Isso é proposital, e imita o comportamento de bibliotecas
//  reais (PyTorch faz o mesmo): ao processar um MINI-BATCH de várias
//  imagens (Parte 8), chamamos forward()+backward() uma vez por imagem, e
//  os gradientes de cada imagem se ACUMULAM -- para, no final do batch, o
//  Optimizer atualizar os pesos usando a média/soma de todas elas, em vez
//  de cada imagem "brigando" para mover os pesos sozinha. Por isso existe
//  zeroGradients(): ela deve ser chamada no INÍCIO de cada novo batch,
//  antes do primeiro backward() -- esquecer de chamá-la é um bug clássico
//  (e sutil) em código de deep learning: os gradientes do batch anterior
//  ficariam "vazando" para o batch seguinte.
//
// ============================================================================

class Dense {
public:
    Dense(size_t inputSize, size_t outputSize)
        : inputSize_(inputSize), outputSize_(outputSize),
          weights_(1, outputSize, inputSize, 0.0),
          biases_(outputSize, 0.0),
          weightGradients_(1, outputSize, inputSize, 0.0),
          biasGradients_(outputSize, 0.0) {
    }

    // Forward: z = W*x + b. Guarda 'input' (lastInput_) porque o PASSO 1
    // do backward (dL/dW_{ij} = dL/dz_i * x_j) precisa exatamente desse
    // valor de x mais tarde.
    std::vector<double> forward(const std::vector<double>& input) {
        if (input.size() != inputSize_) {
            std::ostringstream msg;
            msg << "Dense::forward : entrada tem " << input.size()
                << " valores, mas a camada espera " << inputSize_;
            throw std::invalid_argument(msg.str());
        }

        lastInput_ = input; // cache para o backward (ver PASSO 1)

        std::vector<double> z(outputSize_, 0.0);
        for (size_t i = 0; i < outputSize_; ++i) {
            double soma = biases_[i];
            for (size_t j = 0; j < inputSize_; ++j) {
                soma += weights_(0, i, j) * input[j];
            }
            z[i] = soma;
        }
        return z;
    }

    // Backward: recebe dL/dz (gradOutput) e devolve dL/dx. Acumula
    // dL/dW e dL/db internamente (ver PASSOS 1, 2 e 3 acima).
    std::vector<double> backward(const std::vector<double>& gradOutput) {
        if (gradOutput.size() != outputSize_) {
            std::ostringstream msg;
            msg << "Dense::backward : gradOutput tem " << gradOutput.size()
                << " valores, mas a camada tem " << outputSize_ << " saídas";
            throw std::invalid_argument(msg.str());
        }
        if (lastInput_.size() != inputSize_) {
            throw std::logic_error(
                "Dense::backward chamado antes de qualquer forward() -- "
                "não há entrada memorizada para calcular dL/dW.");
        }

        // PASSO 1 + PASSO 2: acumula dL/dW (outer product) e dL/db (cópia
        // direta de gradOutput) para cada neurônio de saída i.
        for (size_t i = 0; i < outputSize_; ++i) {
            const double gi = gradOutput[i];
            biasGradients_[i] += gi; // PASSO 2

            for (size_t j = 0; j < inputSize_; ++j) {
                weightGradients_(0, i, j) += gi * lastInput_[j]; // PASSO 1
            }
        }

        // PASSO 3: dL/dx_j = soma_i( gradOutput_i * W_{ij} ) -- note que
        // este laço percorre os MESMOS pesos do passo 1, só que somando
        // "na direção contrária" (para cada entrada j, somamos sobre
        // todos os neurônios de saída i que a usaram).
        std::vector<double> gradInput(inputSize_, 0.0);
        for (size_t j = 0; j < inputSize_; ++j) {
            double soma = 0.0;
            for (size_t i = 0; i < outputSize_; ++i) {
                soma += gradOutput[i] * weights_(0, i, j);
            }
            gradInput[j] = soma;
        }

        return gradInput;
    }

    // Zera os gradientes acumulados. Deve ser chamada antes do primeiro
    // backward() de cada novo mini-batch (ver explicação acima).
    void zeroGradients() {
        weightGradients_.fill(0.0);
        std::fill(biasGradients_.begin(), biasGradients_.end(), 0.0);
    }

    // Inicialização PROVISÓRIA (mantida apenas para comparação/depuração
    // -- a partir da Parte 7, use initializeWeightsHe() ou
    // initializeWeightsXavier() abaixo, que têm justificativa estatística
    // de verdade).
    void initializeWeightsPlaceholder(unsigned seed = 42) {
        weights_.randomizeUniform(-0.1, 0.1, seed);
        // biases_ permanece em zero, pela mesma razão explicada em Conv2D.
    }

    // He Initialization -- use quando esta Dense for seguida de ReLU
    // (todas as camadas escondidas deste projeto). fan_in = inputSize_,
    // como explicado em WeightInit.h.
    void initializeWeightsHe(unsigned seed = 42) {
        WeightInit::heUniform(weights_, inputSize_, seed);
    }

    // Xavier Initialization -- use na última camada, cuja saída alimenta
    // a Softmax em vez de uma ReLU. fan_in = inputSize_,
    // fan_out = outputSize_.
    void initializeWeightsXavier(unsigned seed = 42) {
        WeightInit::xavierUniform(weights_, inputSize_, outputSize_, seed);
    }

    size_t inputSize() const { return inputSize_; }
    size_t outputSize() const { return outputSize_; }

    Tensor& weights() { return weights_; }
    const Tensor& weights() const { return weights_; }
    std::vector<double>& biases() { return biases_; }
    const std::vector<double>& biases() const { return biases_; }

    // Acesso aos gradientes acumulados -- usado pelo Optimizer (Parte 6)
    // para de fato atualizar os pesos, e pela NeuralNetwork (Parte 8)
    // para ESCALAR os gradientes de um mini-batch (ver
    // NeuralNetwork::scaleGradients) -- por isso as duas versões,
    // const e não-const, como já fazíamos com weights()/biases().
    Tensor& weightGradients() { return weightGradients_; }
    const Tensor& weightGradients() const { return weightGradients_; }
    std::vector<double>& biasGradients() { return biasGradients_; }
    const std::vector<double>& biasGradients() const { return biasGradients_; }

private:
    size_t inputSize_;
    size_t outputSize_;

    Tensor weights_;              // forma (1, outputSize_, inputSize_)
    std::vector<double> biases_;  // tamanho outputSize_

    std::vector<double> lastInput_; // cache do último forward() -- ver PASSO 1

    Tensor weightGradients_;              // mesma forma de weights_
    std::vector<double> biasGradients_;   // mesma forma de biases_
};
