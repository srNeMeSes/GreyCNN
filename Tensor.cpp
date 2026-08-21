#include "Tensor.h"

// ============================================================================
//  Tensor.cpp — implementação
// ============================================================================

Tensor::Tensor()
    : channels_(0), height_(0), width_(0), data_() {
    // Tensor vazio: nenhuma memória é alocada ainda. Serve como estado
    // "neutro" antes de sabermos a forma real (ex.: um membro de classe que
    // será atribuído depois no construtor de outra camada).
}

Tensor::Tensor(size_t channels, size_t height, size_t width, double initialValue)
    : channels_(channels), height_(height), width_(width),
      // channels*height*width = quantidade total de "casas" (slots) do
      // volume. Alocamos TUDO de uma vez, de uma só vez, em um bloco
      // contíguo — é essa a alocação única que nos dá a vantagem de cache
      // explicada no cabeçalho.
      data_(channels * height * width, initialValue) {
}

void Tensor::checkBounds(size_t c, size_t y, size_t x) const {
    if (c >= channels_ || y >= height_ || x >= width_) {
        std::ostringstream msg;
        msg << "Tensor::at fora dos limites: pedido (c=" << c << ", y=" << y
            << ", x=" << x << ") mas a forma é (channels=" << channels_
            << ", height=" << height_ << ", width=" << width_ << ")";
        throw std::out_of_range(msg.str());
    }
}

double& Tensor::at(size_t c, size_t y, size_t x) {
    checkBounds(c, y, x);
    return data_[index(c, y, x)];
}

const double& Tensor::at(size_t c, size_t y, size_t x) const {
    checkBounds(c, y, x);
    return data_[index(c, y, x)];
}

double Tensor::operator()(size_t c, size_t y, size_t x) const {
    // Versão "rápida", sem checkBounds. Assume que quem chamou já garantiu
    // que os índices são válidos (por exemplo, porque vieram de um laço
    // 'for' que percorre exatamente 0..height_-1 e 0..width_-1).
    return data_[index(c, y, x)];
}

double& Tensor::operator()(size_t c, size_t y, size_t x) {
    return data_[index(c, y, x)];
}

void Tensor::fill(double value) {
    // std::vector::assign substitui todo o conteúdo pelo valor dado. Usado,
    // por exemplo, para "zerar" um tensor de gradientes no início de cada
    // passo de treinamento, antes de acumular as contribuições de cada
    // camada durante o backpropagation.
    std::fill(data_.begin(), data_.end(), value);
}

void Tensor::randomizeUniform(double low, double high, unsigned seed) {
    // std::mt19937 é um gerador de números pseudoaleatórios de alta
    // qualidade (Mersenne Twister). std::uniform_real_distribution garante
    // que cada valor em [low, high] tenha a mesma probabilidade de ser
    // sorteado — é essa a definição de "uniforme".
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> distribution(low, high);
    for (double& v : data_) {
        v = distribution(generator);
    }
}

void Tensor::randomizeNormal(double mean, double stddev, unsigned seed) {
    // std::normal_distribution sorteia valores seguindo uma curva Gaussiana
    // (formato de "sino") centrada em 'mean', com dispersão controlada por
    // 'stddev' (desvio padrão). A maioria dos valores sorteados fica
    // próxima de 'mean'; valores muito distantes são raros. Esta é a base
    // matemática da inicialização "He Normal" e "Xavier Normal", que serão
    // implementadas na camada Dense/Conv2D usando esta função com um
    // stddev calculado a partir do tamanho da camada.
    std::mt19937 generator(seed);
    std::normal_distribution<double> distribution(mean, stddev);
    for (double& v : data_) {
        v = distribution(generator);
    }
}

Tensor Tensor::operator+(const Tensor& other) const {
    if (data_.size() != other.data_.size()) {
        throw std::invalid_argument("Tensor::operator+ : tensores com tamanhos diferentes");
    }
    Tensor result(channels_, height_, width_);
    for (size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] + other.data_[i];
    }
    return result;
}

Tensor& Tensor::operator+=(const Tensor& other) {
    if (data_.size() != other.data_.size()) {
        throw std::invalid_argument("Tensor::operator+= : tensores com tamanhos diferentes");
    }
    for (size_t i = 0; i < data_.size(); ++i) {
        data_[i] += other.data_[i];
    }
    return *this;
}

Tensor Tensor::operator-(const Tensor& other) const {
    if (data_.size() != other.data_.size()) {
        throw std::invalid_argument("Tensor::operator- : tensores com tamanhos diferentes");
    }
    Tensor result(channels_, height_, width_);
    for (size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] - other.data_[i];
    }
    return result;
}

Tensor Tensor::operator*(double scalar) const {
    // Multiplicação por escalar: cada elemento é multiplicado pelo mesmo
    // número. É esta operação, combinada com operator-, que vai implementar
    // a "regra de atualização" do SGD:
    //
    //      peso_novo = peso_antigo - taxa_aprendizado * gradiente
    //
    // que em código vira algo como:
    //
    //      pesos = pesos - (gradiente * taxaAprendizado);
    //
    Tensor result(channels_, height_, width_);
    for (size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] * scalar;
    }
    return result;
}

Tensor& Tensor::operator*=(double scalar) {
    for (double& v : data_) {
        v *= scalar;
    }
    return *this;
}

Tensor Tensor::hadamard(const Tensor& other) const {
    if (data_.size() != other.data_.size()) {
        throw std::invalid_argument("Tensor::hadamard : tensores com tamanhos diferentes");
    }
    Tensor result(channels_, height_, width_);
    for (size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] * other.data_[i];
    }
    return result;
}

std::vector<double> Tensor::toVector() const {
    // Como o buffer interno JÁ é contíguo e já está na ordem certa
    // (canal -> linha -> coluna), "achatar" é literalmente devolver uma
    // cópia do buffer. Não existe nenhuma reordenação de dados aqui — essa
    // é a maior vantagem prática do layout escolhido.
    return data_;
}

Tensor Tensor::fromVector(const std::vector<double>& v, size_t channels, size_t height, size_t width) {
    if (v.size() != channels * height * width) {
        throw std::invalid_argument(
            "Tensor::fromVector : tamanho do vetor não bate com channels*height*width");
    }
    Tensor result(channels, height, width);
    result.data_ = v; // cópia direta, pelo mesmo motivo explicado em toVector()
    return result;
}

void Tensor::print(std::ostream& os) const {
    os << "Tensor(channels=" << channels_ << ", height=" << height_
       << ", width=" << width_ << ")\n";
    for (size_t c = 0; c < channels_; ++c) {
        os << " Canal " << c << ":\n";
        for (size_t y = 0; y < height_; ++y) {
            os << "  [ ";
            for (size_t x = 0; x < width_; ++x) {
                os << (*this)(c, y, x);
                if (x + 1 < width_) os << ", ";
            }
            os << " ]\n";
        }
    }
}
