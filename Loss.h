#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <sstream>

// ============================================================================
//  NAMESPACE: Loss -- Cross Entropy
// ============================================================================
//
//  PARA QUE SERVE
//  -----------------
//  Até agora sabemos calcular a saída da rede (um vetor de probabilidades,
//  via Softmax) e sabemos propagar gradientes para trás através de
//  qualquer camada (Dense, Conv2D, MaxPooling). Falta a peça que CONECTA
//  as duas pontas: uma função que meça "o quão errada" a previsão da rede
//  estava, e cujo gradiente sirva de PONTO DE PARTIDA para todo o
//  backward que já construímos (foi exatamente esse gradiente que
//  fabricamos "de mentirinha" em todos os testes das Partes 5 e do
//  backward de Conv2D/MaxPooling -- agora vamos calculá-lo de verdade).
//
//  DEFINIÇÃO
//  -----------
//  Para um problema de K classes, com p = (p_1, ..., p_K) a distribuição
//  de probabilidades PREVISTA pela rede (a saída da Softmax) e
//  y = (y_1, ..., y_K) a distribuição VERDADEIRA (no nosso caso, um vetor
//  one-hot: 1 na posição da classe correta, 0 nas demais), a perda de
//  Cross Entropy é:
//
//      L = - soma_k ( y_k * ln(p_k) )
//
//  Como y é one-hot (y_c = 1 para a classe correta c, e 0 para todas as
//  outras), todos os termos da soma somem exceto um:
//
//      L = -ln(p_c)      (c = índice da classe correta)
//
//  INTUIÇÃO: por que isso mede "o quão errada" a previsão está
//  ------------------------------------------------------------------
//  -ln(p_c) é uma função que vale 0 quando p_c = 1 (a rede acertou com
//  100% de confiança -- perda mínima possível) e cresce SEM LIMITE quando
//  p_c se aproxima de 0 (a rede estava extremamente confiante na resposta
//  ERRADA -- perda tendendo a infinito). Isso é uma propriedade desejável:
//  queremos punir DESPROPORCIONALMENTE mais um erro "confiante" do que um
//  erro "hesitante". Veremos isso concretamente no teste desta parte,
//  comparando a perda de uma previsão razoável com a de uma previsão
//  confiante e errada.
//
//  ESTABILIDADE NUMÉRICA: por que existe um EPSILON abaixo
//  ------------------------------------------------------------
//  Se p_c fosse exatamente 0.0 (pode acontecer por arredondamento de
//  ponto flutuante, mesmo que a Softmax matematicamente nunca produza
//  zero exato), ln(0) é -infinito, e a perda "explode" para infinito,
//  corrompendo o treinamento. Por segurança, limitamos p_c a nunca ser
//  menor que um EPSILON minúsculo antes de calcular o logaritmo.
//
// ============================================================================
//
//  ================================================================
//  O GRADIENTE COMBINADO: Softmax + Cross Entropy (dedução completa)
//  ================================================================
//
//  Na Parte 4, adiamos a derivada da Softmax isolada porque ela é uma
//  Jacobiana KxK (cada p_i depende de TODOS os z_j, por causa do
//  denominador compartilhado). Agora vamos calcular algo mais específico
//  e mais útil: não "a derivada da Softmax sozinha", e sim dL/dz_i --
//  o quanto a PERDA final muda quando o LOGIT z_i muda, já passando por
//  dentro da Softmax. É esse vetor que vamos entregar directamente para
//  Dense::backward() da última camada.
//
//  PASSO 1 -- as duas peças que precisamos multiplicar e somar (regra da
//  cadeia geral, quando z_i influencia várias saídas intermediárias p_k):
//
//      dL/dz_i = soma_k [ (dL/dp_k) * (dp_k/dz_i) ]
//
//  PASSO 2 -- dL/dp_k: direto da definição L = -soma_k(y_k * ln(p_k)):
//
//      dL/dp_k = -y_k / p_k
//
//  PASSO 3 -- dp_k/dz_i: a Jacobiana da Softmax, com dois casos (usando a
//  regra do quociente, u/v, u'=du/dz_i, v'=dv/dz_i, sobre
//  p_k = e^(z_k) / S, onde S = soma_j e^(z_j)):
//
//    Caso k == i:  u = e^(z_i), u' = e^(z_i);  v = S, v' = e^(z_i)
//        dp_i/dz_i = [e^(z_i)*S - e^(z_i)*e^(z_i)] / S^2
//                  = (e^(z_i)/S) * ((S - e^(z_i))/S)
//                  = p_i * (1 - p_i)
//
//    Caso k != i:  u = e^(z_k), u' = 0 (não depende de z_i); v = S, v' = e^(z_i)
//        dp_k/dz_i = [0*S - e^(z_k)*e^(z_i)] / S^2 = -(e^(z_k)/S)*(e^(z_i)/S)
//                  = -p_k * p_i
//
//  PASSO 4 -- substituindo os PASSOS 2 e 3 na soma do PASSO 1, separando o
//  termo k==i dos termos k!=i:
//
//      dL/dz_i = (-y_i/p_i)*(p_i*(1-p_i))  +  soma_{k!=i} [ (-y_k/p_k)*(-p_k*p_i) ]
//
//  Simplificando cada pedaço (repare que p_i e p_k se CANCELAM nos dois
//  termos -- é aí que a "mágica" da simplificação acontece):
//
//      = -y_i*(1-p_i)  +  soma_{k!=i} ( y_k * p_i )
//      = -y_i + y_i*p_i + p_i * soma_{k!=i}(y_k)
//      = -y_i + p_i * ( y_i + soma_{k!=i}(y_k) )
//      = -y_i + p_i * soma_k(y_k)
//
//  PASSO 5 -- último truque: y é uma distribuição de probabilidade válida
//  (no nosso caso, one-hot), então soma_k(y_k) = 1 SEMPRE. Substituindo:
//
//      dL/dz_i = -y_i + p_i * 1 = p_i - y_i
//
//  RESULTADO FINAL, surpreendentemente simples:
//
//      dL/dz_i = p_i - y_i        (ou, em vetores: dL/dz = p - y)
//
//  "O gradiente de cada logit é exatamente a diferença entre o que a rede
//  previu e o que era verdade." Se a rede previu p_c=0.9 para a classe
//  certa (y_c=1), o gradiente daquele logit é -0.1 (pequeno ajuste). Se
//  previu p_c=0.1 para a classe certa, o gradiente é -0.9 (ajuste muito
//  maior) -- o tamanho do "empurrão" durante o treinamento é proporcional
//  ao tamanho do erro, exatamente como a intuição pede.
//
// ============================================================================

namespace Loss {

// Menor probabilidade permitida antes do logaritmo -- ver "ESTABILIDADE
// NUMÉRICA" acima.
constexpr double EPSILON = 1e-12;

// Constrói um vetor one-hot: todos zeros, exceto 1.0 na posição
// 'classIndex'. Conveniência para transformar um rótulo simples (ex.:
// "a imagem 42 é da classe 1 = cachorro") no vetor 'y' usado pela perda.
inline std::vector<double> oneHot(size_t classIndex, size_t numClasses) {
    if (classIndex >= numClasses) {
        std::ostringstream msg;
        msg << "Loss::oneHot : classIndex=" << classIndex
            << " fora do intervalo [0, " << numClasses << ")";
        throw std::invalid_argument(msg.str());
    }
    std::vector<double> result(numClasses, 0.0);
    result[classIndex] = 1.0;
    return result;
}

// L = -soma_k( y_k * ln(p_k) ) -- ver "DEFINIÇÃO" acima.
inline double crossEntropy(const std::vector<double>& predicted,
                            const std::vector<double>& target) {
    if (predicted.size() != target.size()) {
        throw std::invalid_argument(
            "Loss::crossEntropy : predicted e target têm tamanhos diferentes");
    }
    double loss = 0.0;
    for (size_t i = 0; i < predicted.size(); ++i) {
        // std::max(..., EPSILON) implementa o "clamp" explicado acima --
        // nunca deixa o argumento do log chegar a zero.
        const double p = std::max(predicted[i], EPSILON);
        loss += -target[i] * std::log(p);
    }
    return loss;
}

// dL/dz = p - y -- o resultado da dedução completa acima. 'predicted' é a
// saída DA SOFTMAX (não os logits!); 'target' é o vetor one-hot da classe
// verdadeira. O vetor devolvido é exatamente o que se passa para
// Dense::backward() da última camada da rede.
inline std::vector<double> softmaxCrossEntropyGradient(
    const std::vector<double>& predicted, const std::vector<double>& target) {
    if (predicted.size() != target.size()) {
        throw std::invalid_argument(
            "Loss::softmaxCrossEntropyGradient : predicted e target têm tamanhos diferentes");
    }
    std::vector<double> gradient(predicted.size());
    for (size_t i = 0; i < predicted.size(); ++i) {
        gradient[i] = predicted[i] - target[i];
    }
    return gradient;
}

} // namespace Loss
