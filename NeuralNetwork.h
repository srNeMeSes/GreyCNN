#pragma once

#include "Tensor.h"
#include "Conv2D.h"
#include "MaxPooling.h"
#include "Flatten.h"
#include "Dense.h"
#include "Activations.h"
#include "Optimizer.h"
#include <vector>
#include <cstddef>
#include <string>

// ============================================================================
//  CLASSE: NeuralNetwork
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  É a classe que finalmente MONTA a arquitetura inteira, encadeando todas
//  as peças construídas nas Partes 1-7 na ordem certa, e orquestrando o
//  forward/backward completos -- ponta a ponta, da imagem crua até a
//  previsão, e da perda de volta até o gradiente de cada peso da rede.
//
//  A ARQUITETURA (fixa, para o problema gato-vs-cachorro)
//  ------------------------------------------------------------
//      entrada (3, H, W)
//        -> Conv2D(3->8,  3x3, pad=1)  -> ReLU -> MaxPool(2x2)   -- (8,  H/2,  W/2)
//        -> Conv2D(8->16, 3x3, pad=1)  -> ReLU -> MaxPool(2x2)   -- (16, H/4,  W/4)
//        -> Flatten                                              -- (16*H/4*W/4)
//        -> Dense(->64)  -> ReLU
//        -> Dense(64->2)                                         -- logits
//        -> Softmax (aplicada FORA da rede, ver forward() abaixo)
//
//  Por que só 2 camadas convolucionais e uma Dense escondida pequena: este
//  projeto prioriza CLAREZA sobre desempenho de classificação (ver o
//  objetivo do enunciado) -- uma arquitetura pequena treina em segundos
//  neste código não-otimizado, o que importa mais aqui do que competir
//  por acurácia de estado da arte.
//
//  POR QUE forward()/backward() SEPARAM ATIVAÇÃO E CAMADA (outra vez)
//  -----------------------------------------------------------------------
//  Como já em Dense.h e Conv2D.h: cada camada devolve sua PRÉ-ativação
//  (z), e a ReLU é aplicada separadamente, com o 'z' correspondente
//  guardado em um membro (lastConv1Z_, lastConv2Z_, lastDenseHiddenZ_)
//  para o backward calcular a derivada local da ReLU no momento certo --
//  exatamente o mesmo padrão já testado "na mão" na Parte 5
//  (Dense->ReLU->Dense) e na Parte 6 (Cross Entropy), só que agora
//  encadeado em TODAS as 6 camadas de uma vez.
//
//  updateWeights(): POR QUE É GENÉRICO EM VEZ DE CHAMAR CADA CAMADA
//  -----------------------------------------------------------------------
//  Em vez de escrever "atualize os filtros da conv1, depois os da conv2,
//  depois os pesos da dense..." explicitamente (o que duplicaria a mesma
//  sequência de chamadas 2 vezes, uma para SGD e outra para Momentum),
//  reunimos TODOS os parâmetros da rede (pesos em forma de Tensor de um
//  lado, biases em forma de vector<double> do outro) em duas listas
//  genéricas -- collectTensorParams()/collectVectorParams() -- e cada
//  operação que precisa "passar por todo mundo" (zerar, escalar, ou
//  atualizar) percorre essas listas UMA VEZ SÓ. É o mesmo princípio de
//  reutilização de código que já guiou o projeto inteiro (Tensor
//  reaproveitado como matriz, Activations reaproveitadas em vetor e
//  volume): a lógica "para cada parâmetro, faça X" não deveria ser escrita
//  6 vezes só porque a rede tem 6 conjuntos de pesos diferentes.
//
//  SALVAR/CARREGAR PESOS (formato .gcnn)
//  -----------------------------------------------------------------------
//  saveWeights()/loadWeights() reaproveitam EXATAMENTE as mesmas listas
//  genéricas de collectTensorParams()/collectVectorParams() -- a mesma
//  ideia de "não repetir a travessia dos parâmetros 4 vezes" que já
//  motivou updateWeights() se aplica aqui: serializar é só mais uma
//  operação que "passa por todo mundo", desta vez escrevendo (ou lendo)
//  cada Tensor/vector<double> em disco em vez de atualizá-lo. Por isso
//  esta função não precisa saber NADA sobre a arquitetura específica
//  (quantos filtros a conv1 tem, etc.) -- se a arquitetura mudar no
//  futuro, salvar/carregar continuam funcionando sem alteração nenhuma,
//  desde que collectTensorParams()/collectVectorParams() sejam
//  atualizadas (o que já seria necessário de qualquer forma). Ver a
//  especificação completa do formato de arquivo no comentário de
//  NeuralNetwork.cpp.
//
// ============================================================================

class NeuralNetwork {
public:
    // inputHeight/inputWidth: forma da imagem de entrada (ex.: 32, 32).
    // numClasses: quantos neurônios a camada de saída deve ter (2, no
    // nosso caso: gato/cachorro).
    NeuralNetwork(size_t inputHeight, size_t inputWidth, size_t numClasses = 2);

    // Inicializa todos os pesos: He nas camadas seguidas de ReLU (as duas
    // Conv2D e a Dense escondida), Xavier na Dense final (ver
    // WeightInit.h, Parte 7).
    void initializeWeights(unsigned seed = 42);

    // Forward completo: imagem normalizada (3, H, W) -> probabilidades
    // (após Softmax, tamanho numClasses). Não-const: guarda tudo que o
    // backward vai precisar (cada camada já cacheia o que é seu; esta
    // classe cacheia adicionalmente os 'z' de cada ReLU, ver acima).
    std::vector<double> forward(const Tensor& image);

    // Backward completo: recebe dL/dz DOS LOGITS FINAIS (o resultado de
    // Loss::softmaxCrossEntropyGradient -- ver Parte 6) e propaga por
    // TODAS as 6 camadas, acumulando gradientes em cada uma. Não
    // atualiza pesos -- isso é updateWeights(), abaixo, chamado depois de
    // processar um mini-batch inteiro (ver Trainer, Parte 8).
    void backward(const std::vector<double>& gradLogits);

    // Zera os gradientes acumulados de TODAS as camadas com parâmetros --
    // chamar no início de cada mini-batch, antes do primeiro backward().
    void zeroGradients();

    // Multiplica TODOS os gradientes acumulados por 'factor' -- usado
    // pelo Trainer para tirar a MÉDIA dos gradientes de um mini-batch
    // (factor = 1/tamanhoDoBatch) antes de atualizar os pesos, para que o
    // tamanho do batch não mude a escala efetiva do passo de treinamento.
    void scaleGradients(double factor);

    // Atualiza todos os pesos usando o otimizador fornecido. Duas
    // sobrecargas (SGD e Momentum) -- ambas percorrem as mesmas listas
    // genéricas de parâmetros (ver explicação acima), então oferecer as
    // duas custa muito pouco código extra.
    void updateWeights(const SGD& optimizer);
    void updateWeights(const Momentum& optimizer);

    // Salva TODOS os pesos treinados (filtros, matrizes de pesos e
    // biases de todas as camadas) em 'path', num formato binário próprio
    // (extensão .gcnn -- ver especificação completa em NeuralNetwork.cpp).
    // Por padrão salva em "modelo.gcnn" no diretório atual.
    void saveWeights(const std::string& path = "modelo.gcnn");

    // Carrega pesos de um arquivo .gcnn salvo anteriormente, SUBSTITUINDO
    // os pesos atuais desta rede. A rede precisa já estar construída com
    // a MESMA arquitetura (mesmo inputHeight/inputWidth/numClasses) usada
    // para salvar o arquivo -- caso contrário, uma exceção clara é
    // lançada (em vez de silenciosamente carregar pesos incompatíveis).
    void loadWeights(const std::string& path = "modelo.gcnn");

private:
    // Guardados para validar, em loadWeights(), que um arquivo .gcnn foi
    // salvo por uma rede com A MESMA arquitetura desta (ver
    // NeuralNetwork.cpp).
    size_t inputHeight_;
    size_t inputWidth_;
    size_t numClasses_;

    Conv2D conv1_;
    MaxPooling pool1_;
    Conv2D conv2_;
    MaxPooling pool2_;
    Flatten flatten_;
    Dense denseHidden_;
    Dense denseOutput_;

    // Pré-ativações (z) cacheadas durante o forward, para o backward
    // calcular a derivada local de cada ReLU no momento certo.
    Tensor lastConv1Z_;
    Tensor lastConv2Z_;
    std::vector<double> lastDenseHiddenZ_;

    // Buffers de velocidade para o Momentum -- ver a explicação de
    // "onde fica a velocidade" em Optimizer.h. Alocados/redimensionados
    // sob demanda na primeira chamada de updateWeights(Momentum).
    std::vector<Tensor> velocityTensors_;
    std::vector<std::vector<double>> velocityVectors_;

    // Referências a TODOS os parâmetros da rede (pesos+gradientes), na
    // forma Tensor e na forma vector<double> respectivamente -- ver a
    // explicação de updateWeights() acima. São pequenas structs de
    // ponteiros (não donas de memória), reconstruídas a cada chamada
    // (baratas: só copiam ponteiros, nunca dados).
    struct TensorParam { Tensor* param; Tensor* grad; };
    struct VectorParam { std::vector<double>* param; std::vector<double>* grad; };

    std::vector<TensorParam> collectTensorParams();
    std::vector<VectorParam> collectVectorParams();

    // Calcula quantos valores saem de Flatten depois de conv1+pool1+
    // conv2+pool2, a partir das camadas JÁ CONSTRUÍDAS -- usado para
    // saber o inputSize de denseHidden_ na lista de inicialização do
    // construtor (ver NeuralNetwork.cpp). Precisa receber as camadas por
    // parâmetro em vez de acessar 'this->conv1_' etc. porque, na lista de
    // inicialização, denseHidden_ ainda está sendo construído -- mas
    // conv1_/pool1_/conv2_/pool2_ já existem nesse ponto, por serem
    // declarados ANTES na classe (a ordem de inicialização de membros
    // segue a ordem de DECLARAÇÃO, não a ordem escrita na lista).
    static size_t computeFlattenedSize(const Conv2D& c1, const MaxPooling& p1,
                                        const Conv2D& c2, const MaxPooling& p2,
                                        size_t inputHeight, size_t inputWidth);
};
