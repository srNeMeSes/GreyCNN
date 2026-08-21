#pragma once

#include "NeuralNetwork.h"
#include "Dataset.h"
#include "Optimizer.h"
#include <vector>
#include <string>
#include <ostream>

// ============================================================================
//  ESTRUTURA: EvaluationResult
// ============================================================================
//
//  Reúne as quatro métricas pedidas pelo enunciado (Accuracy, Precision,
//  Recall, F1 Score) mais a Matriz de Confusão que as origina. Calculadas
//  de forma GENÉRICA para K classes (não hard-coded para 2), reaproveitando
//  a mesma Softmax de K saídas desde a Parte 4 -- mesmo o projeto tendo
//  exatamente 2 classes (gato/cachorro), nada aqui assume isso.
//
//  A MATRIZ DE CONFUSÃO é a fonte de tudo: confusionMatrix[i][j] = número
//  de amostras cuja classe VERDADEIRA é i e que a rede PREVIU como j. A
//  diagonal (i==j) conta os acertos; fora da diagonal, os erros.
//
//  A partir dela, para cada classe c:
//    TP (verdadeiro positivo)  = confusionMatrix[c][c]
//    FP (falso positivo)       = soma da COLUNA c, exceto a própria diagonal
//                                (amostras que a rede disse "é c" mas não eram)
//    FN (falso negativo)       = soma da LINHA c, exceto a própria diagonal
//                                (amostras que eram c, mas a rede errou)
//
//    Precision_c = TP / (TP + FP)   "de tudo que a rede chamou de c, quanto
//                                     ela acertou?" -- penaliza alarmes falsos.
//    Recall_c    = TP / (TP + FN)   "de tudo que REALMENTE era c, quanto a
//                                     rede encontrou?" -- penaliza casos perdidos.
//    F1_c = 2*Precision*Recall / (Precision+Recall)   média harmônica das
//                                     duas -- só fica alta se AMBAS forem
//                                     altas (diferente da média aritmética,
//                                     que "perdoa" uma métrica baixa se a
//                                     outra for muito alta).
//
// ============================================================================

struct EvaluationResult {
    double accuracy = 0.0;
    std::vector<double> precisionPerClass;
    std::vector<double> recallPerClass;
    std::vector<double> f1PerClass;
    std::vector<std::vector<size_t>> confusionMatrix; // [classeVerdadeira][classePrevista]
    std::vector<std::string> classNames;

    void print(std::ostream& os) const;
};

// ============================================================================
//  ESTRUTURA: Prediction
// ============================================================================
struct Prediction {
    size_t classIndex;
    double probability;                    // probabilidade da classe prevista
    std::vector<double> allProbabilities;  // vetor completo (uma prob. por classe)
};

// ============================================================================
//  CLASSE: Trainer
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  É quem efetivamente RODA o treinamento (épocas, mini-batches), avalia a
//  rede treinada e expõe predict() para uso em uma imagem nova. Não
//  contém NENHUMA lógica de rede neural em si -- tudo isso já mora em
//  NeuralNetwork; o Trainer só orquestra QUANDO e QUANTAS VEZES chamar
//  forward()/backward()/updateWeights(), e faz a contabilidade
//  (loss, accuracy, tempo, métricas) em cima disso.
//
//  POR QUE O OTIMIZADOR AQUI É SEMPRE Momentum (mesmo se você quiser SGD)
//  ------------------------------------------------------------------------
//  Lembre da fórmula de Momentum (Parte 6): v = beta*v + (1-beta)*grad,
//  peso -= taxa*v. Com beta=0, ela vira v = grad, peso -= taxa*grad --
//  EXATAMENTE a fórmula do SGD puro. Ou seja, SGD é matematicamente um
//  CASO PARTICULAR de Momentum (beta=0). Em vez de o Trainer escolher
//  entre dois tipos de otimizador (o que exigiria um ponteiro/variant
//  polimórfico só para isso), ele guarda um único Momentum, e você decide
//  se quer o comportamento de SGD puro passando momentumBeta=0.0 ao
//  construir o Trainer. NeuralNetwork::updateWeights ainda oferece as
//  duas sobrecargas (SGD e Momentum) separadamente, para quem quiser usar
//  a rede fora do Trainer -- ver os testes da Parte 6/8.
//
// ============================================================================

class Trainer {
public:
    Trainer(NeuralNetwork& network, double learningRate, double momentumBeta = 0.9)
        : network_(network), optimizer_(learningRate, momentumBeta) {}

    // Treina por 'epochs' épocas, em mini-batches de 'batchSize' amostras.
    // Embaralha 'trainData' a cada época (por isso não é const). Imprime o
    // progresso de cada época (Loss, Accuracy, Tempo) em 'os'.
    void train(std::vector<Sample>& trainData, size_t epochs, size_t batchSize,
               unsigned shuffleSeed, std::ostream& os);

    // Avalia a rede (sem alterar nenhum peso) em 'data', devolvendo
    // Accuracy, Precision/Recall/F1 por classe e a Matriz de Confusão.
    EvaluationResult evaluate(const std::vector<Sample>& data,
                               const std::vector<std::string>& classNames);

    // Prediz a classe de UMA imagem já carregada e normalizada (ver
    // Dataset::loadAndResizeImage / Sample::image).
    Prediction predict(const Tensor& image);

private:
    NeuralNetwork& network_;
    Momentum optimizer_;
};
