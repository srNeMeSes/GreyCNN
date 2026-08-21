#pragma once

#include "Tensor.h"
#include <vector>
#include <cstddef>
#include <stdexcept>

// ============================================================================
//  OTIMIZADORES: SGD e Momentum
// ============================================================================
//
//  PARA QUE SERVEM
//  -----------------
//  Depois do backward, cada camada tem seus gradientes (dL/dW, dL/db)
//  acumulados (Dense::weightGradients(), Conv2D::filterGradients(), etc).
//  O Otimizador é quem decide, a partir desses gradientes, COMO exatamente
//  mudar cada peso para reduzir a perda. "Como calcular o gradiente" e
//  "o que fazer com o gradiente" são responsabilidades DELIBERADAMENTE
//  separadas neste projeto -- é por isso que os otimizadores abaixo não
//  sabem nada sobre Dense ou Conv2D, só sabem operar sobre um parâmetro
//  (Tensor ou vector<double>) e seu gradiente correspondente.
//
// ============================================================================

// ----------------------------------------------------------------------
//  SGD -- Stochastic Gradient Descent (Descida de Gradiente Estocástica)
// ----------------------------------------------------------------------
//
//  A regra de atualização mais simples que existe:
//
//      peso_novo = peso_antigo - taxaAprendizado * gradiente
//
//  "Estocástica" se refere ao fato de que, na prática (Parte 8), o
//  gradiente usado a cada passo vem de UM MINI-BATCH (um pequeno
//  subconjunto aleatório dos dados), não do dataset inteiro -- por isso
//  ele é uma estimativa "ruidosa" do verdadeiro gradiente médio, mas
//  muito mais barata de calcular, e na prática funciona bem.
//
//  O PAPEL DA TAXA DE APRENDIZADO (learning rate)
//  --------------------------------------------------
//  Controla o TAMANHO do passo dado na direção oposta ao gradiente
//  (lembre: o gradiente aponta na direção de MAIOR crescimento da perda,
//  por isso subtraímos, para caminhar na direção que a DIMINUI).
//    - Taxa grande demais: o passo "pula" para o outro lado do mínimo,
//      podendo divergir (a perda aumenta em vez de diminuir).
//    - Taxa pequena demais: convergência correta, porém extremamente
//      lenta -- muitas épocas de treinamento para chegar a algum lugar.
//  Não existe uma fórmula fechada para o valor "certo" -- é um
//  hiperparâmetro escolhido por tentativa e ajuste (a Parte 8 vai deixar
//  isso configurável no loop de treinamento).
// ----------------------------------------------------------------------

class SGD {
public:
    explicit SGD(double learningRate) : learningRate_(learningRate) {
        if (learningRate_ <= 0.0) {
            throw std::invalid_argument("SGD: taxa de aprendizado deve ser positiva");
        }
    }

    // Atualiza um parâmetro em forma de Tensor (ex.: Dense::weights(),
    // um filtro de Conv2D). Reaproveita os operadores aritméticos que já
    // construímos em Tensor.h -- é exatamente o exemplo que os
    // comentários de Tensor::operator* previam desde a Parte 1.
    void update(Tensor& param, const Tensor& grad) const {
        param = param - grad * learningRate_;
    }

    // Atualiza um parâmetro em forma de vetor (ex.: Dense::biases()).
    void update(std::vector<double>& param, const std::vector<double>& grad) const {
        if (param.size() != grad.size()) {
            throw std::invalid_argument("SGD::update : param e grad têm tamanhos diferentes");
        }
        for (size_t i = 0; i < param.size(); ++i) {
            param[i] -= learningRate_ * grad[i];
        }
    }

    double learningRate() const { return learningRate_; }

private:
    double learningRate_;
};

// ----------------------------------------------------------------------
//  MOMENTUM
// ----------------------------------------------------------------------
//
//  PROBLEMA QUE RESOLVE: o SGD puro reage SÓ ao gradiente do passo atual,
//  ignorando completamente a "história" dos passos anteriores. Isso causa
//  dois problemas práticos: (1) em regiões onde a superfície de perda
//  forma um "vale estreito" (a direção correta de descida é sutil, mas
//  há paredes íngremes dos lados), o SGD fica "zigue-zagueando" de uma
//  parede a outra em vez de seguir suavemente o fundo do vale; (2) perto
//  de mínimos locais rasos ou platôs (regiões quase planas), o gradiente
//  fica pequeno demais e o SGD praticamente para de progredir.
//
//  A ANALOGIA FÍSICA (de onde vem o nome): imagine uma bolinha pesada
//  rolando morro abaixo, em vez de um ponto sem massa que só anda na
//  direção exata do declive atual. A bolinha acumula VELOCIDADE: mesmo
//  que o declive local mude de direção ligeiramente, sua inércia a
//  mantém seguindo, em boa parte, a direção geral em que já vinha
//  descendo -- isso suaviza o zigue-zague e ajuda a atravessar pequenos
//  platôs "por inércia".
//
//  A FÓRMULA (uma média móvel exponencial do gradiente)
//  ----------------------------------------------------------------------
//  Mantemos, para CADA parâmetro, uma "velocidade" v (começando em 0),
//  atualizada a cada passo como:
//
//      v_novo = beta * v_antigo + (1 - beta) * gradiente
//      peso_novo = peso_antigo - taxaAprendizado * v_novo
//
//  beta (entre 0 e 1, tipicamente 0.9) controla "quanta memória" a
//  velocidade tem: beta=0 reduz Momentum a SGD puro (v_novo = gradiente
//  sempre); beta perto de 1 dá MUITA inércia (a velocidade quase não
//  muda a cada passo, suavizando bastante, mas reagindo mais devagar a
//  mudanças reais no gradiente). Esta fórmula é, matematicamente, a mesma
//  de uma média móvel exponencial (EWMA): cada v_novo é uma mistura entre
//  "manter o que já tínhamos" e "incorporar a novidade".
//
//  Repare no comportamento de "rampa de aquecimento": como v começa em 0,
//  os primeiros passos têm velocidade PEQUENA (ainda não acumularam
//  histórico), crescendo gradualmente até se aproximar do valor do
//  gradiente típico -- vamos ver esse efeito exatamente no teste desta
//  parte, comparando os primeiros passos do Momentum com o que o SGD puro
//  faria no mesmo lugar.
//
//  (Existem refinamentos, como "correção de viés" nos primeiros passos --
//  usada, por exemplo, no otimizador Adam -- que compensam matematicamente
//  essa rampa de aquecimento inicial. Não implementamos isso aqui por não
//  fazer parte do escopo desta parte; SGD e Momentum "puros" já ilustram
//  bem a ideia central.)
//
//  ONDE FICA A "VELOCIDADE"
//  ----------------------------
//  Diferente do gradiente (que cada camada já acumula em si mesma, como
//  Dense::weightGradients()), a velocidade é um estado que PERTENCE ao
//  otimizador, não à camada -- afinal, é perfeitamente possível treinar a
//  mesma camada com otimizadores diferentes em experimentos diferentes.
//  Para manter esta classe simples (sem precisar de um "registro" de
//  parâmetros, que só faria sentido a partir da Parte 8, quando a rede
//  inteira existir como um objeto só), quem CHAMA update() é responsável
//  por guardar e passar a própria variável de velocidade -- uma por
//  parâmetro (um Tensor de velocidade para os pesos de uma Dense, outro
//  vector<double> de velocidade para seus bias, e assim por diante).
// ----------------------------------------------------------------------

class Momentum {
public:
    Momentum(double learningRate, double beta = 0.9)
        : learningRate_(learningRate), beta_(beta) {
        if (learningRate_ <= 0.0) {
            throw std::invalid_argument("Momentum: taxa de aprendizado deve ser positiva");
        }
        if (beta_ < 0.0 || beta_ >= 1.0) {
            throw std::invalid_argument("Momentum: beta deve estar em [0, 1)");
        }
    }

    // 'velocity' é o estado persistente deste parâmetro específico -- o
    // CHAMADOR deve criar um Tensor do MESMO tamanho de 'param' (pode
    // começar zerado, ver Tensor(...) com initialValue=0.0) e continuar
    // passando a MESMA variável a cada passo de treinamento, para que a
    // "memória" realmente se acumule ao longo do tempo.
    void update(Tensor& param, const Tensor& grad, Tensor& velocity) const {
        // v_novo = beta*v_antigo + (1-beta)*gradiente
        velocity = velocity * beta_ + grad * (1.0 - beta_);
        // peso_novo = peso_antigo - taxaAprendizado * v_novo
        param = param - velocity * learningRate_;
    }

    void update(std::vector<double>& param, const std::vector<double>& grad,
                std::vector<double>& velocity) const {
        if (param.size() != grad.size() || param.size() != velocity.size()) {
            throw std::invalid_argument("Momentum::update : tamanhos incompatíveis");
        }
        for (size_t i = 0; i < param.size(); ++i) {
            velocity[i] = beta_ * velocity[i] + (1.0 - beta_) * grad[i];
            param[i] -= learningRate_ * velocity[i];
        }
    }

    double learningRate() const { return learningRate_; }
    double beta() const { return beta_; }

private:
    double learningRate_;
    double beta_;
};
