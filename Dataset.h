#pragma once

#include "Tensor.h"
#include <vector>
#include <string>
#include <cstddef>

// ============================================================================
//  CLASSE: Dataset
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  É a ponte entre "um monte de arquivos de imagem espalhados em pastas"
//  e "os Tensores normalizados que Conv2D::forward() sabe processar".
//  Reúne, em um só lugar, as seis etapas que o projeto pede:
//
//    1) localizar automaticamente todas as imagens de cada classe;
//    2) identificar a classe pela PASTA em que a imagem está (não pelo
//       nome do arquivo -- é a estrutura Dataset/<classe>/*.* que decide);
//    3) carregar (decodificar) cada arquivo de imagem;
//    4) redimensionar para um tamanho fixo (ex.: 64x64) -- necessário
//       porque a rede espera SEMPRE a mesma forma de entrada, mas fotos
//       reais vêm em tamanhos arbitrários;
//    5) converter para RGB e normalizar os pixels para [0,1];
//    6) embaralhar e separar em treino/teste.
//
//  SOBRE stb_image.h (a única dependência externa deste projeto)
//  -------------------------------------------------------------------
//  Decodificar um arquivo JPEG/PNG de verdade (interpretar os bytes
//  comprimidos do formato e reconstruir a grade de pixels) é um problema
//  de compressão de dados, não de Deep Learning -- é exatamente o tipo de
//  tarefa que o enunciado do projeto permite delegar a uma biblioteca
//  ("leitura de imagens"). Usamos a stb_image.h (domínio público,
//  https://github.com/nothings/stb), um header único e amplamente usado
//  para essa única finalidade: abrir o arquivo e devolver uma grade crua
//  de bytes (0-255) por canal. TUDO que vem depois disso -- redimensionar,
//  normalizar, e é claro toda a CNN -- é implementado manualmente neste
//  projeto, como o restante das Partes 1-6.
//
//  NOTA SOBRE OS DADOS DE TESTE DESTA PARTE: para testar o pipeline sem
//  depender de fotos reais de gatos/cachorros, geramos algumas imagens
//  sintéticas simples no formato .ppm (um formato de imagem cru, sem
//  compressão, fácil de gerar programaticamente) em Dataset/cat/ e
//  Dataset/dog/. O loader funciona igualmente bem com .jpg/.png/.bmp reais
//  -- é só trocar os arquivos nas pastas quando você tiver fotos de
//  verdade; nenhum código muda.
//
//  REDIMENSIONAMENTO: por que é feito NA MÃO (interpolação bilinear)
//  ------------------------------------------------------------------------
//  Diferente da decodificação do arquivo, redimensionar uma imagem já
//  carregada é um algoritmo simples o bastante -- e relevante o bastante
//  para quem está aprendendo processamento de imagens -- para
//  implementarmos nós mesmos, em vez de delegar a outra biblioteca. A
//  técnica usada é interpolação BILINEAR: para cada pixel da imagem de
//  SAÍDA, calculamos onde ele "cairia" na grade da imagem de ENTRADA (uma
//  posição fracionária, não necessariamente um pixel exato), e
//  combinamos os 4 pixels de entrada mais próximos, com peso proporcional
//  à proximidade. Ver a implementação em Dataset.cpp para a fórmula
//  completa.
//
// ============================================================================

// Uma amostra do dataset: uma imagem já carregada, redimensionada e
// normalizada (Tensor de forma (3, targetHeight, targetWidth), valores em
// [0,1]), junto com o índice da classe correta (posição dentro do vetor
// de nomes de classe passado ao construtor de Dataset).
struct Sample {
    Tensor image;
    size_t label;
};

class Dataset {
public:
    // rootDir: pasta que contém uma subpasta por classe (ex.: "Dataset").
    // classNames: nomes das subpastas, na ORDEM que define o índice de
    // cada classe (ex.: {"cat", "dog"} -> cat=0, dog=1).
    // targetHeight/targetWidth: tamanho fixo para o qual TODA imagem é
    // redimensionada.
    Dataset(const std::string& rootDir, const std::vector<std::string>& classNames,
            size_t targetHeight, size_t targetWidth);

    // Embaralha a ordem das amostras (Fisher-Yates, via std::shuffle) --
    // importante para que um mini-batch de treinamento (Parte 8) não veja
    // "só gatos, depois só cachorros" em sequência, o que enviesaria os
    // gradientes de cada batch.
    void shuffle(unsigned seed);

    // Divide as amostras em treino/teste. trainRatio em (0,1): fração das
    // amostras que vai para 'trainOut' (ex.: 0.8 = 80% treino, 20% teste).
    // Chame DEPOIS de shuffle(), para que a divisão não fique enviesada
    // pela ordem original dos arquivos.
    void splitTrainTest(double trainRatio, std::vector<Sample>& trainOut,
                         std::vector<Sample>& testOut) const;

    size_t size() const { return samples_.size(); }
    const std::vector<Sample>& samples() const { return samples_; }
    const std::vector<std::string>& classNames() const { return classNames_; }

    size_t targetHeight() const { return targetHeight_; }
    size_t targetWidth() const { return targetWidth_; }

private:
    std::vector<Sample> samples_;
    std::vector<std::string> classNames_;
    size_t targetHeight_;
    size_t targetWidth_;

    // Carrega UM arquivo de imagem (via stb_image), converte para um
    // Tensor (3, altura_original, largura_original) com valores em
    // [0,255], e então redimensiona para (3, targetHeight_, targetWidth_).
    static Tensor loadAndResizeImage(const std::string& path,
                                      size_t targetHeight, size_t targetWidth);

    // Interpolação bilinear -- ver explicação completa acima e a
    // implementação comentada em Dataset.cpp.
    static Tensor bilinearResize(const Tensor& source, size_t targetHeight, size_t targetWidth);

    // Lista, em ordem alfabética, os caminhos completos de todos os
    // arquivos regulares dentro de 'directory' (não entra em
    // subdiretórios). Usa std::filesystem (C++17), disponível na
    // biblioteca padrão -- não é uma "biblioteca de imagem", é
    // manipulação de arquivos, permitida pelo enunciado.
    static std::vector<std::string> listFilesInDirectory(const std::string& directory);
};
