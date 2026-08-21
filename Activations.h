#pragma once

#include "Tensor.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

// ============================================================================
//  NAMESPACE: Activations
// ============================================================================
//
//  PARA QUE SERVEM AS FUNÇÕES DE ATIVAÇÃO
//  -----------------------------------------
//  Toda camada Conv2D e Dense, por baixo, só faz SOMAS PONDERADAS (produtos
//  e somas). Se empilhássemos várias dessas camadas sem mais nada entre
//  elas, o resultado final continuaria sendo, matematicamente, apenas uma
//  soma ponderada dos pixels originais -- por mais camadas que
//  empilhássemos, a rede inteira colapsaria em algo equivalente a UMA ÚNICA
//  camada linear, incapaz de aprender padrões complexos (como "isto é uma
//  orelha de gato").
//
//  As funções de ativação resolvem isso introduzindo NÃO-LINEARIDADE: cada
//  uma aplica uma transformação não-linear ao resultado de uma camada,
//  antes de repassar para a próxima. É essa não-linearidade, repetida
//  camada após camada, que dá à rede a capacidade de aproximar funções
//  complexas.
//
//  Implementamos três, cada uma com um papel diferente na arquitetura:
//
//    - ReLU:    usada nas camadas ESCONDIDAS (depois de Conv2D e depois das
//                Dense intermediárias).
//    - Sigmoid: função auxiliar, útil quando queremos UM ÚNICO número
//                entre 0 e 1 (ex.: uma probabilidade binária).
//    - Softmax: usada na CAMADA DE SAÍDA, quando o problema é classificar
//                entre várias classes (no nosso caso, gato vs. cachorro
//                modelados como 2 neurônios de saída).
//
//  Voltaremos a estas três funções muitas vezes: o backward de cada camada
//  (Parte 5 em diante) sempre multiplica o gradiente que chega pela
//  DERIVADA da ativação usada naquele ponto -- é a regra da cadeia em
//  ação. É por isso que cada ativação abaixo vem acompanhada da sua
//  derivada, mesmo que ainda não a estejamos "encaixando" no
//  backpropagation nesta parte.
//
// ============================================================================

namespace Activations {

// ----------------------------------------------------------------------
//  RELU -- Rectified Linear Unit
// ----------------------------------------------------------------------
//
//  Definição:      relu(x) = max(0, x)
//  Derivada:       relu'(x) = 1 se x > 0,  0 se x < 0
//                  (em x == 0 a função tem um "bico" e não é diferenciável
//                  de verdade; por convenção prática -- a mesma usada por
//                  PyTorch/TensorFlow -- adotamos relu'(0) = 0)
//
//  QUANDO USAR: é a ativação padrão para camadas ESCONDIDAS em CNNs
//  modernas, por três motivos:
//    1) Barata de calcular (só uma comparação, nada de exponenciação).
//    2) A derivada é 0 ou 1 -- não "esmaga" o gradiente para valores
//       positivos, o que ajuda MUITO a evitar o problema do "gradiente
//       que desaparece" (vanishing gradient) em redes profundas, algo
//       que a Sigmoid sofre (ver abaixo).
//    3) Produz ativações esparsas (todo valor negativo vira exatamente
//       zero), o que empiricamente ajuda a rede a aprender representações
//       mais "limpas".
//
//  RISCO CONHECIDO: se um neurônio recebe entradas negativas com
//  frequência demais, sua saída fica sempre 0 e o gradiente também fica
//  sempre 0 -- ele "morre" e para de aprender (chamado de "dying ReLU").
//  Não vamos resolver isso agora (existem variantes como Leaky ReLU para
//  isso), só é bom você saber que esse é um efeito colateral conhecido.
// ----------------------------------------------------------------------

// Versão para Tensor: usada logo depois do forward() de uma Conv2D, sobre
// o volume 3D inteiro de ativações, elemento a elemento.
inline Tensor relu(const Tensor& input) {
    Tensor output(input.channels(), input.height(), input.width());
    for (size_t i = 0; i < input.size(); ++i) {
        output.raw()[i] = std::max(0.0, input.raw()[i]);
    }
    return output;
}

inline Tensor reluDerivative(const Tensor& preActivation) {
    Tensor output(preActivation.channels(), preActivation.height(), preActivation.width());
    for (size_t i = 0; i < preActivation.size(); ++i) {
        output.raw()[i] = (preActivation.raw()[i] > 0.0) ? 1.0 : 0.0;
    }
    return output;
}

// Versão para vetor: usada depois de uma camada Dense escondida (Parte 5),
// onde os dados já não são mais um volume 3D, e sim um vetor 1D.
inline std::vector<double> relu(const std::vector<double>& input) {
    std::vector<double> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = std::max(0.0, input[i]);
    }
    return output;
}

inline std::vector<double> reluDerivative(const std::vector<double>& preActivation) {
    std::vector<double> output(preActivation.size());
    for (size_t i = 0; i < preActivation.size(); ++i) {
        output[i] = (preActivation[i] > 0.0) ? 1.0 : 0.0;
    }
    return output;
}

// ----------------------------------------------------------------------
//  SIGMOID
// ----------------------------------------------------------------------
//
//  Definição:      sigmoid(x) = 1 / (1 + e^(-x))
//  Derivada:       sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
//
//  DE ONDE VEM A DERIVADA (vale a pena ver uma vez): seja s(x) = (1+e^-x)^-1.
//  Pela regra da cadeia, s'(x) = -1*(1+e^-x)^-2 * (-e^-x) = e^-x / (1+e^-x)^2.
//  Reescrevendo e^-x = (1+e^-x) - 1, e substituindo:
//      s'(x) = [(1+e^-x) - 1] / (1+e^-x)^2 = 1/(1+e^-x) - 1/(1+e^-x)^2
//             = s(x) - s(x)^2 = s(x) * (1 - s(x))
//  Ou seja, a derivada se escreve inteiramente EM FUNÇÃO DO PRÓPRIO
//  s(x) -- por isso, na prática, quase nunca recalculamos e^-x de novo:
//  basta reaproveitar o valor de sigmoid(x) que já calculamos no forward.
//
//  QUANDO USAR: sigmoid "espreme" qualquer número real para o intervalo
//  aberto (0, 1) -- ótimo para representar uma PROBABILIDADE. Neste
//  projeto ela fica disponível principalmente como peça auxiliar (por
//  exemplo, se um dia você quiser trocar a saída de 2 neurônios+Softmax
//  por 1 neurônio+Sigmoid para classificação binária). Historicamente
//  sigmoid também foi usada em camadas escondidas, mas caiu em desuso
//  para isso: quando |x| é grande (positivo ou negativo), a curva fica
//  quase "achatada" (saturada) e sua derivada fica próxima de zero -- em
//  uma rede profunda, multiplicar várias dessas derivadas pequenas
//  durante o backward faz o gradiente "sumir" antes de chegar às
//  primeiras camadas (o mesmo problema de vanishing gradient citado
//  acima, mas na versão que a ReLU foi criada para evitar).
// ----------------------------------------------------------------------

inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

inline double sigmoidDerivative(double x) {
    const double s = sigmoid(x);
    return s * (1.0 - s);
}

inline std::vector<double> sigmoid(const std::vector<double>& input) {
    std::vector<double> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = sigmoid(input[i]);
    }
    return output;
}

inline std::vector<double> sigmoidDerivative(const std::vector<double>& input) {
    std::vector<double> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = sigmoidDerivative(input[i]);
    }
    return output;
}

// ----------------------------------------------------------------------
//  SOFTMAX
// ----------------------------------------------------------------------
//
//  Definição, para um vetor x = (x_1, ..., x_K) com K classes:
//
//      softmax(x)_i = e^(x_i) / soma_j( e^(x_j) )
//
//  QUANDO USAR: é a ativação da CAMADA DE SAÍDA quando há K classes
//  mutuamente exclusivas (exatamente o nosso caso: gato OU cachorro, nunca
//  os dois). Ao contrário de ReLU e Sigmoid, que processam cada número de
//  forma independente, Softmax olha para o VETOR INTEIRO de uma vez: ela
//  transforma K números quaisquer (chamados de "logits", as saídas cruas
//  da última camada Dense) em K números que:
//    (a) são todos positivos,
//    (b) somam exatamente 1,
//  ou seja, formam uma distribuição de probabilidade sobre as classes.
//  "A rede está 78% confiante que é cachorro e 22% que é gato" é
//  literalmente o que a saída da Softmax representa.
//
//  POR QUE SUBTRAÍMOS O MÁXIMO ANTES DE EXPONENCIAR (truque de estabilidade
//  numérica, MUITO importante na prática)
//  ------------------------------------------------------------------------
//  e^x cresce extremamente rápido: e^710 já não cabe mais em um double
//  (vira "infinito" por estouro/overflow). Se os logits de uma camada
//  Dense chegarem a valores como 1000 (perfeitamente possível antes da
//  rede estar bem treinada), e^1000 estoura, e a divisão inf/inf resulta
//  em "not a number" (NaN), corrompendo o treinamento inteiro.
//
//  A solução se apoia em uma identidade matemática simples: para qualquer
//  constante c,
//
//      e^(x_i) / soma_j(e^(x_j))  ==  e^(x_i - c) / soma_j(e^(x_j - c))
//
//  (basta multiplicar numerador e denominador por e^(-c) = e^(-c)/e^(-c),
//  que é igual a 1, para ver que nada muda o resultado). Escolhendo
//  c = max(x), garantimos que o maior expoente calculado é sempre
//  e^0 = 1 (nunca estoura), e todos os outros são e^(negativo), ou seja,
//  frações entre 0 e 1 (também nunca estouram). É exatamente essa escolha
//  de c que implementamos abaixo.
//
//  SOBRE A DERIVADA (uma observação, não uma implementação ainda)
//  -------------------------------------------------------------------
//  Diferente de ReLU/Sigmoid, cada saída da Softmax depende de TODOS os
//  valores de entrada (por causa da soma no denominador) -- então sua
//  derivada não é "um número por posição", é uma matriz Jacobiana KxK
//  completa (∂softmax_i/∂x_j, para todo par i,j). Não implementamos essa
//  Jacobiana aqui de propósito: quando combinamos Softmax com a perda
//  Cross Entropy (Parte 6), a matemática das duas se simplifica de forma
//  elegante para uma única subtração vetorial (previsto - alvo). Vamos
//  deduzir essa simplificação com calma na Parte 6, e implementá-la lá
//  diretamente -- computar a Jacobiana completa aqui seria trabalho
//  desperdiçado, porque nunca a usaríamos isolada.
// ----------------------------------------------------------------------

inline std::vector<double> softmax(const std::vector<double>& logits) {
    if (logits.empty()) {
        return {};
    }

    // Passo 1: encontrar o maior valor do vetor, para usar como
    // deslocamento de estabilidade (ver explicação acima).
    const double maximo = *std::max_element(logits.begin(), logits.end());

    // Passo 2: calcular e^(x_i - maximo) para cada posição, e já acumular
    // a soma total (precisamos dela para normalizar no passo 3).
    std::vector<double> exponenciais(logits.size());
    double soma = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        exponenciais[i] = std::exp(logits[i] - maximo);
        soma += exponenciais[i];
    }

    // Passo 3: dividir cada exponencial pela soma total -- é essa divisão
    // que garante que o vetor resultante soma exatamente 1.
    std::vector<double> resultado(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        resultado[i] = exponenciais[i] / soma;
    }
    return resultado;
}

} // namespace Activations
