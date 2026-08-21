// stb_image é uma biblioteca "header-only": o próprio .h contém tanto as
// declarações quanto o código de implementação, ativado pela macro abaixo.
// Essa macro deve ser definida em EXATAMENTE UM arquivo .cpp do projeto
// inteiro (aqui) -- se fosse definida em mais de um, o linker reclamaria
// de símbolos duplicados.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "Dataset.h"
#include <filesystem>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <sstream>

namespace fs = std::filesystem;

// ============================================================================
//  Dataset.cpp — implementação
// ============================================================================

std::vector<std::string> Dataset::listFilesInDirectory(const std::string& directory) {
    if (!fs::exists(directory) || !fs::is_directory(directory)) {
        std::ostringstream msg;
        msg << "Dataset: pasta não encontrada: " << directory;
        throw std::invalid_argument(msg.str());
    }

    std::vector<std::string> paths;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.is_regular_file()) {
            paths.push_back(entry.path().string());
        }
    }

    // Ordem alfabética -- sem isso, a ordem dependeria do sistema de
    // arquivos (não determinística entre execuções), o que tornaria os
    // testes com seed fixa não-reprodutíveis.
    std::sort(paths.begin(), paths.end());
    return paths;
}

Tensor Dataset::bilinearResize(const Tensor& source, size_t targetHeight, size_t targetWidth) {
    const size_t srcH = source.height();
    const size_t srcW = source.width();
    const size_t channels = source.channels();

    Tensor result(channels, targetHeight, targetWidth);

    // Fator de escala: quantos pixels da imagem ORIGINAL correspondem a
    // "andar 1 pixel" na imagem de SAÍDA. Usar (tamanho-1) nos dois lados
    // garante que o último pixel de saída caia exatamente no último pixel
    // de entrada (evita tentar ler 1 posição além da borda).
    const double scaleY = (targetHeight > 1)
        ? static_cast<double>(srcH - 1) / static_cast<double>(targetHeight - 1)
        : 0.0;
    const double scaleX = (targetWidth > 1)
        ? static_cast<double>(srcW - 1) / static_cast<double>(targetWidth - 1)
        : 0.0;

    for (size_t ty = 0; ty < targetHeight; ++ty) {
        // Posição (fracionária!) que o pixel de saída (ty) ocupa na grade
        // de entrada.
        const double sy = ty * scaleY;
        const size_t y0 = static_cast<size_t>(sy);              // pixel de cima
        const size_t y1 = std::min(y0 + 1, srcH - 1);            // pixel de baixo
        const double fy = sy - static_cast<double>(y0);          // "quão perto" de y1 (0..1)

        for (size_t tx = 0; tx < targetWidth; ++tx) {
            const double sx = tx * scaleX;
            const size_t x0 = static_cast<size_t>(sx);            // pixel da esquerda
            const size_t x1 = std::min(x0 + 1, srcW - 1);          // pixel da direita
            const double fx = sx - static_cast<double>(x0);

            for (size_t c = 0; c < channels; ++c) {
                // Interpola horizontalmente nas duas linhas vizinhas (y0 e
                // y1) primeiro...
                const double topo    = source(c, y0, x0) * (1.0 - fx) + source(c, y0, x1) * fx;
                const double baixo   = source(c, y1, x0) * (1.0 - fx) + source(c, y1, x1) * fx;
                // ...depois interpola verticalmente entre os dois
                // resultados -- por isso "BIlinear": uma interpolação
                // linear em cada uma das duas direções.
                result(c, ty, tx) = topo * (1.0 - fy) + baixo * fy;
            }
        }
    }

    return result;
}

Tensor Dataset::loadAndResizeImage(const std::string& path, size_t targetHeight, size_t targetWidth) {
    int largura = 0, altura = 0, canaisNoArquivo = 0;

    // O último argumento (3) força a stb_image a SEMPRE devolver 3 canais
    // (RGB), mesmo que o arquivo original seja escala de cinza (1 canal)
    // ou tenha canal alfa (4 canais) -- é essa a etapa de "converter para
    // RGB" pedida no enunciado, delegada à biblioteca de decodificação
    // porque está intimamente ligada ao próprio processo de decodificar
    // o arquivo.
    unsigned char* dados = stbi_load(path.c_str(), &largura, &altura, &canaisNoArquivo, 3);
    if (dados == nullptr) {
        std::ostringstream msg;
        msg << "Dataset: falha ao carregar imagem '" << path
            << "': " << stbi_failure_reason();
        throw std::runtime_error(msg.str());
    }

    // stb_image devolve os bytes "channels-last, linha por linha"
    // (R,G,B,R,G,B,...). Nosso Tensor é "channels-first" (ver Tensor.h),
    // então a cópia abaixo já faz a REORGANIZAÇÃO entre os dois layouts,
    // além de converter cada byte (0-255) para double.
    Tensor bruta(3, static_cast<size_t>(altura), static_cast<size_t>(largura));
    for (int y = 0; y < altura; ++y) {
        for (int x = 0; x < largura; ++x) {
            const size_t indiceOrigem = (static_cast<size_t>(y) * largura + x) * 3;
            for (int c = 0; c < 3; ++c) {
                bruta(static_cast<size_t>(c), static_cast<size_t>(y), static_cast<size_t>(x)) =
                    static_cast<double>(dados[indiceOrigem + c]);
            }
        }
    }

    stbi_image_free(dados); // stb_image aloca com malloc -- é responsabilidade
                             // de quem chamou liberar a memória.

    // Redimensiona para o tamanho fixo que a rede espera. Ainda em escala
    // 0-255 aqui -- a normalização para [0,1] acontece no chamador
    // (Dataset::Dataset), depois do resize, seguindo literalmente a ordem
    // "redimensionar, então normalizar" do enunciado (embora, sendo o
    // resize uma combinação linear, a ordem não mudaria o resultado
    // numérico -- é só para deixar cada etapa clara e separada).
    return bilinearResize(bruta, targetHeight, targetWidth);
}

Dataset::Dataset(const std::string& rootDir, const std::vector<std::string>& classNames,
                  size_t targetHeight, size_t targetWidth)
    : classNames_(classNames), targetHeight_(targetHeight), targetWidth_(targetWidth) {

    for (size_t classIndex = 0; classIndex < classNames_.size(); ++classIndex) {
        const std::string classDir = rootDir + "/" + classNames_[classIndex];

        // ETAPA 1 + 2: localizar todas as imagens desta classe -- a
        // classe é determinada pela PASTA (classDir), não por nada no
        // nome do arquivo.
        std::vector<std::string> arquivos = listFilesInDirectory(classDir);

        for (const std::string& caminho : arquivos) {
            // ETAPA 3 + 4: carregar e redimensionar (ver loadAndResizeImage).
            Tensor imagem = loadAndResizeImage(caminho, targetHeight_, targetWidth_);

            // ETAPA 5b: normalizar para [0,1] -- simplesmente dividir cada
            // valor (0-255) por 255.0. Isso mantém os valores de entrada
            // da rede numa faixa pequena e padronizada, o que combina
            // diretamente com a escala assumida pelas inicializações
            // Xavier/He (ambas presumem entradas de variância moderada,
            // não valores na casa das centenas).
            imagem *= (1.0 / 255.0);

            samples_.push_back(Sample{std::move(imagem), classIndex});
        }
    }

    if (samples_.empty()) {
        throw std::runtime_error(
            "Dataset: nenhuma imagem encontrada em nenhuma das classes fornecidas");
    }
}

void Dataset::shuffle(unsigned seed) {
    // std::shuffle implementa o algoritmo de Fisher-Yates: percorre o
    // vetor de trás para frente, e para cada posição i sorteia uma
    // posição j em [0,i] para trocar de lugar -- isso garante que TODAS
    // as N! permutações possíveis sejam igualmente prováveis (uma
    // vantagem sobre implementações "ingênuas" de embaralhamento, que
    // costumam enviesar sutilmente algumas permutações).
    std::mt19937 gerador(seed);
    std::shuffle(samples_.begin(), samples_.end(), gerador);
}

void Dataset::splitTrainTest(double trainRatio, std::vector<Sample>& trainOut,
                              std::vector<Sample>& testOut) const {
    if (trainRatio <= 0.0 || trainRatio >= 1.0) {
        throw std::invalid_argument("Dataset::splitTrainTest : trainRatio deve estar em (0,1)");
    }

    const size_t pontoDeCorte =
        static_cast<size_t>(static_cast<double>(samples_.size()) * trainRatio);

    trainOut.assign(samples_.begin(), samples_.begin() + static_cast<std::ptrdiff_t>(pontoDeCorte));
    testOut.assign(samples_.begin() + static_cast<std::ptrdiff_t>(pontoDeCorte), samples_.end());
}
