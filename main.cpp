#include "Dataset.h"
#include "NeuralNetwork.h"
#include "Trainer.h"
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>

// ============================================================================
//  main.cpp — PARTE 8 (final): treinamento, avaliação e predição de ponta a ponta
// ============================================================================
//
//  Este é o main.cpp DEFINITIVO do projeto (os das Partes 1-7 eram só
//  demonstrações isoladas de cada peça nova). Ele espera a seguinte
//  estrutura de pastas, ao lado do executável:
//
//      Dataset/train/cat/*.jpg (ou .png, .ppm, ...)
//      Dataset/train/dog/*.jpg
//      Dataset/tests/cat/*.jpg
//      Dataset/tests/dog/*.jpg
//
// ============================================================================

int main() {
    const size_t tamanhoImagem = 32; // 32x32 -- ver ROTEIRO.md sobre a escolha do tamanho
    const std::vector<std::string> nomesClasses = {"Cat", "Dog"};

    std::cout << "Carregando dados de treino (Dataset/train)...\n";
    Dataset datasetTreino("Dataset/train", nomesClasses, tamanhoImagem, tamanhoImagem);

    std::cout << "Carregando dados de teste (Dataset/tests)...\n";
    Dataset datasetTeste("Dataset/tests", nomesClasses, tamanhoImagem, tamanhoImagem);

    // Trainer::train() embaralha e reordena a cada época -- por isso
    // copiamos as amostras de treino para um vetor próprio, mutável,
    // separado do Dataset original.
    std::vector<Sample> amostrasTreino = datasetTreino.samples();
    const std::vector<Sample>& amostrasTeste = datasetTeste.samples();

    std::cout << "Treino: " << amostrasTreino.size() << " amostras | "
              << "Teste: " << amostrasTeste.size() << " amostras\n\n";

    // ---- Montagem da rede (ver arquitetura completa em NeuralNetwork.h) ----
    NeuralNetwork rede(tamanhoImagem, tamanhoImagem, nomesClasses.size());
    rede.initializeWeights(/*seed=*/42);

    // learningRate e momentumBeta são hiperparâmetros -- valores de
    // partida razoáveis para uma rede pequena como esta. beta=0.9 é o
    // valor clássico de Momentum (ver Parte 6); mudar para beta=0.0 daria
    // SGD puro (ver a explicação em Trainer.h).
    Trainer trainer(rede, /*learningRate=*/0.05, /*momentumBeta=*/0.9);

    std::cout << "=== Treinamento ===\n";
    trainer.train(amostrasTreino, /*epochs=*/30, /*batchSize=*/4,
                   /*shuffleSeed=*/123, std::cout);

    std::cout << "\n=== Avaliação no conjunto de teste ===\n";
    EvaluationResult resultado = trainer.evaluate(amostrasTeste, nomesClasses);
    resultado.print(std::cout);

    std::cout << "\n=== Predição individual (primeira imagem de teste) ===\n";
    const Sample& exemplo = amostrasTeste[0];
    Prediction previsao = trainer.predict(exemplo.image);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Classe verdadeira: " << nomesClasses[exemplo.label] << "\n";
    std::cout << "Classe prevista:   " << nomesClasses[previsao.classIndex]
               << " (probabilidade: " << (previsao.probability * 100.0) << "%)\n";
    std::cout << "Todas as probabilidades: [ ";
    for (size_t i = 0; i < previsao.allProbabilities.size(); ++i) {
        std::cout << nomesClasses[i] << "=" << (previsao.allProbabilities[i] * 100.0) << "% ";
    }
    std::cout << "]\n";

    // ---- Salvando os pesos treinados ----
    // Por padrão salva em "modelo.gcnn" no diretório atual -- passe um
    // caminho diferente como argumento se quiser outro nome/local
    // (ex.: rede.saveWeights("modelos/gato_cachorro_v1.gcnn")).
    std::cout << "\n=== Salvando pesos treinados ===\n";
    const std::string caminhoModelo = "modelo.gcnn";
    rede.saveWeights(caminhoModelo);
    std::cout << "Pesos salvos em '" << caminhoModelo << "'\n";

    // ---- Carregando os pesos em uma rede NOVA, para provar que funciona ----
    // Construímos uma segunda NeuralNetwork do zero (pesos aleatórios,
    // sem treinar) e carregamos nela o arquivo que acabamos de salvar. Se
    // saveWeights()/loadWeights() estiverem corretos, essa rede "nova"
    // deve se comportar EXATAMENTE como a 'rede' já treinada, mesmo nunca
    // tendo visto um mini-batch sequer.
    std::cout << "\n=== Carregando pesos em uma rede nova (verificação) ===\n";
    NeuralNetwork redeCarregada(tamanhoImagem, tamanhoImagem, nomesClasses.size());
    redeCarregada.initializeWeights(/*seed=*/999); // pesos aleatórios DIFERENTES, de propósito
    redeCarregada.loadWeights(caminhoModelo);

    Trainer trainerCarregado(redeCarregada, /*learningRate=*/0.05); // otimizador não importa aqui -- só vamos avaliar/prever
    EvaluationResult resultadoCarregado = trainerCarregado.evaluate(amostrasTeste, nomesClasses);

    std::cout << "Accuracy da rede ORIGINAL (já impressa acima): "
              << (resultado.accuracy * 100.0) << "%\n";
    std::cout << "Accuracy da rede CARREGADA do arquivo:          "
              << (resultadoCarregado.accuracy * 100.0) << "%\n";
    std::cout << (resultado.accuracy == resultadoCarregado.accuracy
                      ? "-> Idênticas: o roundtrip de salvar/carregar preservou os pesos exatamente.\n"
                      : "-> ALERTA: divergiram -- algo está errado em saveWeights/loadWeights.\n");

    return 0;
}
