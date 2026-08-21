#pragma once

#include "Tensor.h"
#include <vector>

// ============================================================================
//  CLASSE: Flatten
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  Depois de algumas camadas Conv2D + MaxPooling, temos um volume 3D (por
//  exemplo, 8 canais de 16x16). A camada Dense que vem a seguir (Parte 5)
//  não entende "volume" -- ela entende apenas "um vetor de N números", onde
//  cada posição do vetor está ligada a cada neurônio da camada por um peso
//  individual. Flatten faz essa ponte: ela reorganiza o volume 3D em um
//  único vetor 1D, sem alterar NENHUM valor -- só a "forma" em que eles são
//  vistos.
//
//  POR QUE ISSO É (quase) DE GRAÇA NESTE PROJETO
//  ------------------------------------------------
//  Lembre do que foi explicado em Tensor.h: o Tensor já guarda seus dados
//  internamente como um único std::vector<double> contíguo, na ordem
//  canal -> linha -> coluna. Ou seja, "achatar" um Tensor não exige
//  reorganizar nada na memória -- é literalmente devolver uma cópia do
//  buffer que já existe (Tensor::toVector(), implementado na Parte 1).
//  Flatten, então, é praticamente uma casca fina em volta de
//  toVector()/fromVector(), cujo papel real é apenas GUARDAR a forma
//  original (channels, height, width) para que o backward saiba como
//  "desachatar" o gradiente de volta.
//
//  FORWARD E BACKWARD
//  ---------------------
//  - forward(volume) -> vetor: achata o volume, e memoriza sua forma.
//  - backward(gradienteVetor) -> volume: reconstrói um Tensor com a MESMA
//    forma que a entrada original tinha, usando os valores do vetor de
//    gradiente na mesma ordem em que foram achatados.
//
//  Isto é diferente de Conv2D e MaxPooling: ali, o backward precisa de
//  matemática de verdade (regra da cadeia, argmax, soma de contribuições
//  compartilhadas). Aqui, o backward é uma operação de "remontagem" --
//  não muda nenhum valor, só devolve a forma 3D que a camada anterior
//  espera receber. É por isso que já podemos implementar o backward de
//  Flatten agora, mesmo sem ainda termos estudado a regra da cadeia em
//  detalhe (isso vem na Parte 5, com a camada Dense).
//
// ============================================================================

class Flatten {
public:
    // Achata o volume de entrada em um vetor 1D e memoriza a forma
    // original (necessária para o backward).
    std::vector<double> forward(const Tensor& input) {
        lastChannels_ = input.channels();
        lastHeight_ = input.height();
        lastWidth_ = input.width();
        return input.toVector();
    }

    // Reconstrói o volume 3D a partir de um vetor de gradiente, usando a
    // forma memorizada no último forward(). Lança uma exceção clara se
    // forward() ainda não tiver sido chamado nesta instância (channels_==0
    // significa "nenhuma forma memorizada ainda").
    Tensor backward(const std::vector<double>& gradient) const {
        if (lastChannels_ == 0 && lastHeight_ == 0 && lastWidth_ == 0) {
            throw std::logic_error(
                "Flatten::backward chamado antes de qualquer forward() -- "
                "não há forma memorizada para reconstruir o volume.");
        }
        return Tensor::fromVector(gradient, lastChannels_, lastHeight_, lastWidth_);
    }

    // Tamanho do vetor achatado -- útil para saber com quantas entradas a
    // primeira camada Dense da rede deve ser construída, uma vez que se
    // conheça a forma de saída das camadas Conv2D/MaxPooling anteriores.
    static size_t flattenedSize(size_t channels, size_t height, size_t width) {
        return channels * height * width;
    }

private:
    size_t lastChannels_ = 0;
    size_t lastHeight_ = 0;
    size_t lastWidth_ = 0;
};
