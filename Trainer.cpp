#include "Trainer.h"
#include "Loss.h"
#include "Utils.h"
#include <algorithm>
#include <random>
#include <chrono>
#include <iomanip>
#include <iostream>

// ============================================================================
//  Trainer.cpp — implementação
// ============================================================================

void Trainer::train(std::vector<Sample>& trainData, size_t epochs, size_t batchSize,
                     unsigned shuffleSeed, std::ostream& os) {
    std::mt19937 gerador(shuffleSeed);

    for (size_t epoca = 1; epoca <= epochs; ++epoca) {
        const auto inicio = std::chrono::steady_clock::now();

        // Reembaralhar A CADA ÉPOCA (não só uma vez no início) evita que
        // os mesmos mini-batches se repitam exatamente igual em toda
        // época -- isso ajuda o treinamento a generalizar melhor, em vez
        // de "decorar" agrupamentos fixos de amostras.
        std::shuffle(trainData.begin(), trainData.end(), gerador);

        double perdaAcumulada = 0.0;
        size_t acertos = 0;

        for (size_t inicioBatch = 0; inicioBatch < trainData.size(); inicioBatch += batchSize) {
            const size_t fimBatch = std::min(inicioBatch + batchSize, trainData.size());

            // zeroGradients() ANTES do primeiro backward() do batch -- ver
            // a explicação de acumulação em Dense.h/Conv2D.h (Partes 5/6).
            network_.zeroGradients();

            for (size_t i = inicioBatch; i < fimBatch; ++i) {
                const Sample& amostra = trainData[i];

                std::vector<double> probs = network_.forward(amostra.image);
                std::vector<double> alvo = Loss::oneHot(amostra.label, probs.size());

                perdaAcumulada += Loss::crossEntropy(probs, alvo);
                if (Utils::argmax(probs) == amostra.label) {
                    ++acertos;
                }

                std::vector<double> gradLogits = Loss::softmaxCrossEntropyGradient(probs, alvo);
                network_.backward(gradLogits); // ACUMULA -- não atualiza pesos ainda
            }

            // Média dos gradientes do batch (em vez de soma): assim o
            // TAMANHO do batch não muda a escala efetiva do passo de
            // treinamento -- um batch de 32 amostras dá um passo do
            // MESMO tamanho, em média, que um batch de 4.
            const size_t tamanhoBatchReal = fimBatch - inicioBatch;
            network_.scaleGradients(1.0 / static_cast<double>(tamanhoBatchReal));

            network_.updateWeights(optimizer_);
        }

        const double perdaMedia = perdaAcumulada / static_cast<double>(trainData.size());
        const double acuraciaMedia = static_cast<double>(acertos) / static_cast<double>(trainData.size());

        const auto fim = std::chrono::steady_clock::now();
        const double segundos = std::chrono::duration<double>(fim - inicio).count();

        os << std::fixed;
        os << "Época " << epoca << "/" << epochs
           << " | Loss: " << std::setprecision(4) << perdaMedia
           << " | Accuracy: " << std::setprecision(2) << (acuraciaMedia * 100.0) << "%"
           << " | Tempo: " << std::setprecision(3) << segundos << "s\n";
    }
}

EvaluationResult Trainer::evaluate(const std::vector<Sample>& data,
                                    const std::vector<std::string>& classNames) {
    const size_t K = classNames.size();

    EvaluationResult resultado;
    resultado.classNames = classNames;
    resultado.confusionMatrix.assign(K, std::vector<size_t>(K, 0));

    size_t acertos = 0;
    for (const Sample& amostra : data) {
        std::vector<double> probs = network_.forward(amostra.image);
        const size_t previsto = Utils::argmax(probs);

        // linha = classe VERDADEIRA, coluna = classe PREVISTA (ver
        // explicação completa em Trainer.h).
        resultado.confusionMatrix[amostra.label][previsto] += 1;

        if (previsto == amostra.label) {
            ++acertos;
        }
    }
    resultado.accuracy = data.empty() ? 0.0 : static_cast<double>(acertos) / data.size();

    resultado.precisionPerClass.assign(K, 0.0);
    resultado.recallPerClass.assign(K, 0.0);
    resultado.f1PerClass.assign(K, 0.0);

    for (size_t c = 0; c < K; ++c) {
        const size_t tp = resultado.confusionMatrix[c][c];
        size_t fp = 0, fn = 0;
        for (size_t i = 0; i < K; ++i) {
            if (i == c) continue;
            fp += resultado.confusionMatrix[i][c]; // coluna c, fora da diagonal
            fn += resultado.confusionMatrix[c][i]; // linha c, fora da diagonal
        }

        const double precisao = (tp + fp > 0)
            ? static_cast<double>(tp) / static_cast<double>(tp + fp) : 0.0;
        const double recall = (tp + fn > 0)
            ? static_cast<double>(tp) / static_cast<double>(tp + fn) : 0.0;
        const double f1 = (precisao + recall > 0.0)
            ? 2.0 * precisao * recall / (precisao + recall) : 0.0;

        resultado.precisionPerClass[c] = precisao;
        resultado.recallPerClass[c] = recall;
        resultado.f1PerClass[c] = f1;
    }

    return resultado;
}

Prediction Trainer::predict(const Tensor& image) {
    std::vector<double> probs = network_.forward(image);
    const size_t indiceClasse = Utils::argmax(probs);
    return Prediction{indiceClasse, probs[indiceClasse], probs};
}

void EvaluationResult::print(std::ostream& os) const {
    os << std::fixed << std::setprecision(4);
    os << "Accuracy geral: " << (accuracy * 100.0) << "%\n\n";

    os << "Métricas por classe:\n";
    for (size_t c = 0; c < classNames.size(); ++c) {
        os << "  " << classNames[c]
           << " -> Precision: " << precisionPerClass[c]
           << "  Recall: " << recallPerClass[c]
           << "  F1: " << f1PerClass[c] << "\n";
    }

    os << "\nMatriz de Confusão (linhas = classe verdadeira, colunas = classe prevista):\n";
    os << std::setw(12) << " ";
    for (const std::string& nome : classNames) {
        os << std::setw(10) << nome;
    }
    os << "\n";
    for (size_t i = 0; i < classNames.size(); ++i) {
        os << std::setw(12) << classNames[i];
        for (size_t j = 0; j < classNames.size(); ++j) {
            os << std::setw(10) << confusionMatrix[i][j];
        }
        os << "\n";
    }
}
