#include "NeuralNetwork.h"
#include "WeightInit.h"
#include <stdexcept>
#include <fstream>
#include <cstdint>
#include <sstream>

// ============================================================================
//  NeuralNetwork.cpp — implementação
// ============================================================================

size_t NeuralNetwork::computeFlattenedSize(const Conv2D& c1, const MaxPooling& p1,
                                            const Conv2D& c2, const MaxPooling& p2,
                                            size_t inputHeight, size_t inputWidth) {
    const size_t h1 = p1.outputHeight(c1.outputHeight(inputHeight));
    const size_t w1 = p1.outputWidth(c1.outputWidth(inputWidth));
    const size_t h2 = p2.outputHeight(c2.outputHeight(h1));
    const size_t w2 = p2.outputWidth(c2.outputWidth(w1));
    return c2.outChannels() * h2 * w2;
}

NeuralNetwork::NeuralNetwork(size_t inputHeight, size_t inputWidth, size_t numClasses)
    : inputHeight_(inputHeight), inputWidth_(inputWidth), numClasses_(numClasses),
      conv1_(/*inChannels=*/3, /*outChannels=*/8, /*kernelHeight=*/3, /*kernelWidth=*/3,
             /*stride=*/1, /*padding=*/1),
      pool1_(2, 2, 2),
      conv2_(/*inChannels=*/8, /*outChannels=*/16, /*kernelHeight=*/3, /*kernelWidth=*/3,
             /*stride=*/1, /*padding=*/1),
      pool2_(2, 2, 2),
      flatten_(),
      denseHidden_(computeFlattenedSize(conv1_, pool1_, conv2_, pool2_, inputHeight, inputWidth), 64),
      denseOutput_(64, numClasses) {
}

void NeuralNetwork::initializeWeights(unsigned seed) {
    // He nas camadas seguidas de ReLU (as duas Conv2D e a Dense
    // escondida); Xavier na Dense final, que alimenta a Softmax em vez de
    // uma ReLU (ver a convenção adotada em WeightInit.h, Parte 7).
    // Sementes diferentes para cada camada, para que elas não recebam
    // exatamente os mesmos números "por coincidência" de compartilhar a
    // mesma seed.
    conv1_.initializeWeightsHe(seed);
    conv2_.initializeWeightsHe(seed + 1);
    denseHidden_.initializeWeightsHe(seed + 2);
    denseOutput_.initializeWeightsXavier(seed + 3);
}

std::vector<double> NeuralNetwork::forward(const Tensor& image) {
    lastConv1Z_ = conv1_.forward(image);
    Tensor a1 = Activations::relu(lastConv1Z_);
    Tensor p1 = pool1_.forward(a1);

    lastConv2Z_ = conv2_.forward(p1);
    Tensor a2 = Activations::relu(lastConv2Z_);
    Tensor p2 = pool2_.forward(a2);

    std::vector<double> flat = flatten_.forward(p2);

    lastDenseHiddenZ_ = denseHidden_.forward(flat);
    std::vector<double> ah = Activations::relu(lastDenseHiddenZ_);

    std::vector<double> logits = denseOutput_.forward(ah);

    return Activations::softmax(logits);
}

void NeuralNetwork::backward(const std::vector<double>& gradLogits) {
    // Dense final -> Dense escondida (passando pela derivada da ReLU no meio)
    std::vector<double> gradAh = denseOutput_.backward(gradLogits);

    std::vector<double> derivReluH = Activations::reluDerivative(lastDenseHiddenZ_);
    std::vector<double> gradZh(gradAh.size());
    for (size_t i = 0; i < gradAh.size(); ++i) {
        gradZh[i] = gradAh[i] * derivReluH[i]; // elo da corrente: Dense <-> ReLU
    }

    std::vector<double> gradFlat = denseHidden_.backward(gradZh);

    // Flatten -> MaxPooling2 -> Conv2D2 (passando pela derivada da ReLU)
    Tensor gradP2 = flatten_.backward(gradFlat);
    Tensor gradA2 = pool2_.backward(gradP2);

    Tensor derivReluZ2 = Activations::reluDerivative(lastConv2Z_);
    Tensor gradZ2 = gradA2.hadamard(derivReluZ2); // mesmo elo, agora em volume 3D

    Tensor gradP1 = conv2_.backward(gradZ2);

    // MaxPooling1 -> Conv2D1
    Tensor gradA1 = pool1_.backward(gradP1);
    Tensor derivReluZ1 = Activations::reluDerivative(lastConv1Z_);
    Tensor gradZ1 = gradA1.hadamard(derivReluZ1);

    // O gradiente em relação à IMAGEM de entrada não tem para onde ir
    // depois (não há camada anterior) -- mas ainda assim PRECISAMOS
    // chamar conv1_.backward() aqui, porque é essa chamada que acumula
    // dL/dfiltro e dL/dbias da primeira camada. O valor de retorno
    // (gradiente da imagem) simplesmente não é usado por ninguém.
    conv1_.backward(gradZ1);
}

std::vector<NeuralNetwork::TensorParam> NeuralNetwork::collectTensorParams() {
    std::vector<TensorParam> params;

    // Cada filtro em filters() casa, por índice, com o gradiente
    // correspondente em filterGradients() -- é assim que Conv2D constrói
    // os dois vetores (ver Conv2D::Conv2D), sempre em paralelo.
    auto& f1 = conv1_.filters();
    auto& g1 = conv1_.filterGradients();
    for (size_t i = 0; i < f1.size(); ++i) {
        params.push_back({&f1[i], &g1[i]});
    }

    auto& f2 = conv2_.filters();
    auto& g2 = conv2_.filterGradients();
    for (size_t i = 0; i < f2.size(); ++i) {
        params.push_back({&f2[i], &g2[i]});
    }

    params.push_back({&denseHidden_.weights(), &denseHidden_.weightGradients()});
    params.push_back({&denseOutput_.weights(), &denseOutput_.weightGradients()});

    return params;
}

std::vector<NeuralNetwork::VectorParam> NeuralNetwork::collectVectorParams() {
    std::vector<VectorParam> params;

    params.push_back({&conv1_.biases(), &conv1_.biasGradients()});
    params.push_back({&conv2_.biases(), &conv2_.biasGradients()});
    params.push_back({&denseHidden_.biases(), &denseHidden_.biasGradients()});
    params.push_back({&denseOutput_.biases(), &denseOutput_.biasGradients()});

    return params;
}

void NeuralNetwork::zeroGradients() {
    conv1_.zeroGradients();
    conv2_.zeroGradients();
    denseHidden_.zeroGradients();
    denseOutput_.zeroGradients();
}

void NeuralNetwork::scaleGradients(double factor) {
    for (TensorParam& p : collectTensorParams()) {
        *p.grad = (*p.grad) * factor;
    }
    for (VectorParam& p : collectVectorParams()) {
        for (double& g : *p.grad) {
            g *= factor;
        }
    }
}

void NeuralNetwork::updateWeights(const SGD& optimizer) {
    for (TensorParam& p : collectTensorParams()) {
        optimizer.update(*p.param, *p.grad);
    }
    for (VectorParam& p : collectVectorParams()) {
        optimizer.update(*p.param, *p.grad);
    }
}

void NeuralNetwork::updateWeights(const Momentum& optimizer) {
    std::vector<TensorParam> tensorParams = collectTensorParams();
    if (velocityTensors_.size() != tensorParams.size()) {
        velocityTensors_.clear();
        for (TensorParam& p : tensorParams) {
            velocityTensors_.emplace_back(p.param->channels(), p.param->height(),
                                           p.param->width(), 0.0);
        }
    }
    for (size_t i = 0; i < tensorParams.size(); ++i) {
        optimizer.update(*tensorParams[i].param, *tensorParams[i].grad, velocityTensors_[i]);
    }

    std::vector<VectorParam> vectorParams = collectVectorParams();
    if (velocityVectors_.size() != vectorParams.size()) {
        velocityVectors_.clear();
        for (VectorParam& p : vectorParams) {
            velocityVectors_.emplace_back(p.param->size(), 0.0);
        }
    }
    for (size_t i = 0; i < vectorParams.size(); ++i) {
        optimizer.update(*vectorParams[i].param, *vectorParams[i].grad, velocityVectors_[i]);
    }
}

// ============================================================================
//  FORMATO DE ARQUIVO .gcnn
// ============================================================================
//
//  Um arquivo .gcnn é binário (não texto), com o seguinte layout, na
//  ordem exata abaixo. Todos os inteiros são uint64_t; todos os pesos são
//  double (8 bytes) -- os MESMOS tipos já usados internamente pelo
//  Tensor/vector<double> do projeto, então salvar/carregar é, em essência,
//  uma cópia direta de memória para disco e de volta, sem conversão.
//
//    [0:4)   4 bytes ASCII "GCNN"           -- assinatura do formato
//    [4:12)  uint64_t versão                -- hoje sempre 1
//    [12:20) uint64_t inputHeight
//    [20:28) uint64_t inputWidth
//    [28:36) uint64_t numClasses
//
//    -- a partir daqui, para CADA parâmetro em forma de Tensor, na MESMA
//       ordem que collectTensorParams() devolve (filtros da conv1, depois
//       da conv2, depois pesos de denseHidden, depois de denseOutput):
//         uint64_t channels
//         uint64_t height
//         uint64_t width
//         (channels*height*width) valores double, na ordem interna do
//         Tensor (ver Tensor::index -- canal, depois linha, depois coluna)
//
//    -- e então, para CADA parâmetro em forma de vector<double>, na MESMA
//       ordem que collectVectorParams() devolve (bias da conv1, da conv2,
//       de denseHidden, de denseOutput):
//         uint64_t tamanho
//         'tamanho' valores double
//
//  POR QUE A ASSINATURA + VERSÃO + METADADOS DE ARQUITETURA
//  ------------------------------------------------------------
//  A assinatura "GCNN" permite detectar rapidamente se o arquivo não é
//  (ou está corrompido e não é mais) um arquivo deste formato, antes de
//  tentar interpretar o resto dos bytes como pesos. A versão existe para
//  o dia em que o formato precisar mudar (por exemplo, se a arquitetura
//  ganhar uma terceira Conv2D) sem quebrar arquivos .gcnn antigos
//  silenciosamente -- por ora, loadWeights() simplesmente rejeita
//  qualquer versão diferente de 1. Guardar inputHeight/inputWidth/
//  numClasses permite detectar, ANTES de ler um único peso, que o
//  arquivo foi salvo por uma rede com arquitetura diferente da que está
//  tentando carregá-lo -- sem isso, os bytes de um Tensor de forma
//  errada seriam lidos e distribuídos nos lugares errados, corrompendo
//  os pesos silenciosamente (o pior tipo de bug: sem erro nenhum, só uma
//  rede que "aprendeu" errado sem motivo aparente).
//
//  LIMITAÇÃO ACEITA: PORTABILIDADE ENTRE MÁQUINAS DIFERENTES
//  ------------------------------------------------------------
//  Os inteiros e doubles são escritos com a ordem de bytes (endianness) e
//  o layout de ponto flutuante NATIVOS da máquina que salvou o arquivo.
//  Isso é perfeitamente adequado neste projeto (mover um .gcnn entre um
//  PC e um notebook comuns funciona, porque x86 e ARM modernos são todos
//  little-endian), mas um formato "de produção" de verdade normalmente
//  fixaria explicitamente a ordem de bytes na gravação/leitura para
//  garantir portabilidade universal. Fica fora do escopo deste projeto.
//
// ============================================================================

namespace {

constexpr uint64_t GCNN_FORMAT_VERSION = 1;

void writeUint64(std::ostream& os, uint64_t value) {
    os.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

uint64_t readUint64(std::istream& is) {
    uint64_t value = 0;
    is.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}

} // namespace (anônimo -- estes helpers são detalhe de implementação,
  // sem uso fora deste arquivo)

void NeuralNetwork::saveWeights(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error(
            "NeuralNetwork::saveWeights: não foi possível abrir '" + path + "' para escrita");
    }

    out.write("GCNN", 4);
    writeUint64(out, GCNN_FORMAT_VERSION);
    writeUint64(out, inputHeight_);
    writeUint64(out, inputWidth_);
    writeUint64(out, numClasses_);

    for (TensorParam& p : collectTensorParams()) {
        writeUint64(out, p.param->channels());
        writeUint64(out, p.param->height());
        writeUint64(out, p.param->width());
        const std::vector<double>& dados = p.param->raw();
        out.write(reinterpret_cast<const char*>(dados.data()),
                   static_cast<std::streamsize>(dados.size() * sizeof(double)));
    }

    for (VectorParam& p : collectVectorParams()) {
        writeUint64(out, p.param->size());
        out.write(reinterpret_cast<const char*>(p.param->data()),
                   static_cast<std::streamsize>(p.param->size() * sizeof(double)));
    }

    if (!out) {
        throw std::runtime_error(
            "NeuralNetwork::saveWeights: falha ao escrever os dados em '" + path + "'");
    }
}

void NeuralNetwork::loadWeights(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(
            "NeuralNetwork::loadWeights: não foi possível abrir '" + path + "' para leitura");
    }

    char assinatura[4] = {0, 0, 0, 0};
    in.read(assinatura, 4);
    if (!in || assinatura[0] != 'G' || assinatura[1] != 'C' ||
        assinatura[2] != 'N' || assinatura[3] != 'N') {
        throw std::runtime_error(
            "NeuralNetwork::loadWeights: '" + path + "' não é um arquivo .gcnn válido "
            "(assinatura incorreta ou arquivo corrompido)");
    }

    const uint64_t versao = readUint64(in);
    if (versao != GCNN_FORMAT_VERSION) {
        std::ostringstream msg;
        msg << "NeuralNetwork::loadWeights: versão de formato incompatível (arquivo tem versão "
            << versao << ", este código lê apenas a versão " << GCNN_FORMAT_VERSION << ")";
        throw std::runtime_error(msg.str());
    }

    const uint64_t alturaSalva = readUint64(in);
    const uint64_t larguraSalva = readUint64(in);
    const uint64_t classesSalvas = readUint64(in);
    if (alturaSalva != inputHeight_ || larguraSalva != inputWidth_ || classesSalvas != numClasses_) {
        std::ostringstream msg;
        msg << "NeuralNetwork::loadWeights: arquitetura incompatível -- o arquivo '" << path
            << "' foi salvo por uma rede (" << alturaSalva << "x" << larguraSalva << ", "
            << classesSalvas << " classes), mas esta rede foi construída como ("
            << inputHeight_ << "x" << inputWidth_ << ", " << numClasses_ << " classes)";
        throw std::runtime_error(msg.str());
    }

    for (TensorParam& p : collectTensorParams()) {
        const uint64_t c = readUint64(in);
        const uint64_t h = readUint64(in);
        const uint64_t w = readUint64(in);
        if (c != p.param->channels() || h != p.param->height() || w != p.param->width()) {
            throw std::runtime_error(
                "NeuralNetwork::loadWeights: forma de um Tensor no arquivo não confere com "
                "a rede atual -- arquivo corrompido ou de uma arquitetura diferente");
        }
        std::vector<double>& dados = p.param->raw();
        in.read(reinterpret_cast<char*>(dados.data()),
                static_cast<std::streamsize>(dados.size() * sizeof(double)));
    }

    for (VectorParam& p : collectVectorParams()) {
        const uint64_t n = readUint64(in);
        if (n != p.param->size()) {
            throw std::runtime_error(
                "NeuralNetwork::loadWeights: tamanho de um vetor de bias no arquivo não "
                "confere com a rede atual -- arquivo corrompido ou de uma arquitetura diferente");
        }
        in.read(reinterpret_cast<char*>(p.param->data()),
                static_cast<std::streamsize>(p.param->size() * sizeof(double)));
    }

    if (!in) {
        throw std::runtime_error(
            "NeuralNetwork::loadWeights: falha ao ler os dados de '" + path +
            "' (arquivo truncado ou corrompido)");
    }
}
