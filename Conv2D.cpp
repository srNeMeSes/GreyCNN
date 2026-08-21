#include "Conv2D.h"
#include <stdexcept>
#include <sstream>

// ============================================================================
//  Conv2D.cpp — implementação
// ============================================================================

Conv2D::Conv2D(size_t inChannels, size_t outChannels,
               size_t kernelHeight, size_t kernelWidth,
               size_t stride, size_t padding)
    : inChannels_(inChannels), outChannels_(outChannels),
      kernelHeight_(kernelHeight), kernelWidth_(kernelWidth),
      stride_(stride), padding_(padding) {

    if (stride_ == 0) {
        throw std::invalid_argument("Conv2D: stride não pode ser zero");
    }

    // Criamos 'outChannels_' filtros. Cada filtro é um Tensor de forma
    // (inChannels_, kernelHeight_, kernelWidth_), inicialmente zerado --
    // initializeWeightsPlaceholder() (ou, mais adiante, o inicializador
    // Xavier/He) é quem preenche com valores de verdade antes do
    // treinamento começar.
    filters_.reserve(outChannels_);
    for (size_t f = 0; f < outChannels_; ++f) {
        filters_.emplace_back(inChannels_, kernelHeight_, kernelWidth_, 0.0);
    }

    // Um bias por filtro, começando em zero (viés zero é uma escolha
    // segura e universal; diferente dos pesos, não há motivo matemático
    // para começar o bias com valores aleatórios).
    biases_.assign(outChannels_, 0.0);

    // Acumuladores de gradiente, na mesma forma de filters_/biases_,
    // também começando zerados (ver Conv2D::zeroGradients()).
    filterGradients_.reserve(outChannels_);
    for (size_t f = 0; f < outChannels_; ++f) {
        filterGradients_.emplace_back(inChannels_, kernelHeight_, kernelWidth_, 0.0);
    }
    biasGradients_.assign(outChannels_, 0.0);
}

Tensor Conv2D::applyPadding(const Tensor& input, size_t padding) {
    if (padding == 0) {
        return input; // nada a fazer -- devolve uma cópia idêntica
    }

    const size_t paddedHeight = input.height() + 2 * padding;
    const size_t paddedWidth  = input.width()  + 2 * padding;

    // Tensor novo, já nascendo TODO ZERADO -- é exatamente isso que
    // "preenchimento com zeros" significa: criamos uma "moldura" de zeros
    // e colocamos a imagem original no centro dela.
    Tensor padded(input.channels(), paddedHeight, paddedWidth, 0.0);

    for (size_t c = 0; c < input.channels(); ++c) {
        for (size_t y = 0; y < input.height(); ++y) {
            for (size_t x = 0; x < input.width(); ++x) {
                // Deslocamos cada pixel original em 'padding' posições
                // para dentro, deixando exatamente 'padding' zeros de
                // margem em cada lado.
                padded(c, y + padding, x + padding) = input(c, y, x);
            }
        }
    }
    return padded;
}

Tensor Conv2D::removePadding(const Tensor& padded, size_t padding,
                              size_t originalHeight, size_t originalWidth) {
    if (padding == 0) {
        return padded; // nada a recortar
    }

    Tensor result(padded.channels(), originalHeight, originalWidth);
    for (size_t c = 0; c < padded.channels(); ++c) {
        for (size_t y = 0; y < originalHeight; ++y) {
            for (size_t x = 0; x < originalWidth; ++x) {
                // Caminho EXATAMENTE inverso de applyPadding: ali
                // deslocamos padded(y+padding,x+padding) = original(y,x);
                // aqui lemos de volta a mesma posição deslocada.
                result(c, y, x) = padded(c, y + padding, x + padding);
            }
        }
    }
    return result;
}


size_t Conv2D::outputHeight(size_t inputHeight) const {
    // D_saida = floor((D + 2P - K) / S) + 1  -- ver derivação completa no
    // comentário de Conv2D.h. Em C++, a divisão de inteiros (size_t) já
    // trunca (arredonda para baixo), então o floor() é automático aqui.
    const size_t padded = inputHeight + 2 * padding_;
    if (padded < kernelHeight_) {
        throw std::invalid_argument(
            "Conv2D: altura de entrada (+ padding) menor que o kernel");
    }
    return (padded - kernelHeight_) / stride_ + 1;
}

size_t Conv2D::outputWidth(size_t inputWidth) const {
    const size_t padded = inputWidth + 2 * padding_;
    if (padded < kernelWidth_) {
        throw std::invalid_argument(
            "Conv2D: largura de entrada (+ padding) menor que o kernel");
    }
    return (padded - kernelWidth_) / stride_ + 1;
}

void Conv2D::initializeWeightsPlaceholder(unsigned seed) {
    // Valores pequenos e simétricos ao redor de zero. Este intervalo
    // ([-0.1, 0.1]) é um palpite razoável só para testarmos o forward();
    // ele NÃO tem justificativa matemática rigorosa -- essa vem logo
    // abaixo, com Xavier/He, que escolhem a faixa em função do número de
    // conexões de entrada/saída da camada (fan-in/fan-out), para evitar
    // que as ativações "expludam" ou "sumam" à medida que atravessam
    // muitas camadas.
    unsigned currentSeed = seed;
    for (Tensor& kernel : filters_) {
        kernel.randomizeUniform(-0.1, 0.1, currentSeed);
        ++currentSeed; // sementes diferentes -> filtros diferentes entre si
    }
    // Biases continuam em zero -- ver comentário no construtor.
}

void Conv2D::initializeWeightsHe(unsigned seed) {
    // fan_in = quantas multiplicações somadas produzem CADA valor de
    // saída = inChannels_ * kernelHeight_ * kernelWidth_ (ver WeightInit.h).
    const size_t fanIn = inChannels_ * kernelHeight_ * kernelWidth_;
    unsigned currentSeed = seed;
    for (Tensor& kernel : filters_) {
        WeightInit::heUniform(kernel, fanIn, currentSeed);
        ++currentSeed; // sementes diferentes -> filtros diferentes entre si
    }
    // Biases continuam em zero.
}

void Conv2D::initializeWeightsXavier(unsigned seed) {
    const size_t fanIn = inChannels_ * kernelHeight_ * kernelWidth_;
    const size_t fanOut = outChannels_ * kernelHeight_ * kernelWidth_;
    unsigned currentSeed = seed;
    for (Tensor& kernel : filters_) {
        WeightInit::xavierUniform(kernel, fanIn, fanOut, currentSeed);
        ++currentSeed;
    }
}

Tensor Conv2D::forward(const Tensor& input) {
    if (input.channels() != inChannels_) {
        std::ostringstream msg;
        msg << "Conv2D::forward : entrada tem " << input.channels()
            << " canais, mas a camada espera " << inChannels_;
        throw std::invalid_argument(msg.str());
    }

    // PASSO 1: aplicar padding (se houver). A partir daqui, todo o resto
    // do cálculo trabalha em cima do volume JÁ com a borda de zeros --
    // não precisamos mais pensar em "e se a janela sair da imagem?",
    // porque a moldura de zeros garante que ela nunca sai.
    //
    // Guardamos tanto o volume padded quanto a altura/largura ORIGINAIS
    // (antes do padding) -- o backward precisa dos dois: do padded para
    // recalcular os produtos da regra da cadeia, e das dimensões
    // originais para saber quanto recortar no final (ver removePadding).
    lastPaddedInput_ = applyPadding(input, padding_);
    lastInputHeight_ = input.height();
    lastInputWidth_ = input.width();

    const Tensor& padded = lastPaddedInput_;

    const size_t outH = outputHeight(input.height());
    const size_t outW = outputWidth(input.width());

    Tensor output(outChannels_, outH, outW, 0.0);

    // PASSO 2: para cada filtro (cada um vira um canal da saída)...
    for (size_t f = 0; f < outChannels_; ++f) {
        const Tensor& kernel = filters_[f];
        const double bias = biases_[f];

        // PASSO 3: para cada posição de saída (oy, ox)...
        for (size_t oy = 0; oy < outH; ++oy) {
            // baseY/baseX: canto superior-esquerdo da "janela" da entrada
            // que corresponde a esta posição de saída. É aqui que o
            // stride entra em ação -- em vez de andar 1 em 1 pela entrada,
            // andamos 'stride_' em 'stride_' pela entrada a cada passo de
            // 1 em 1 na saída. É exatamente isso que faz a saída "encolher"
            // quando o stride aumenta.
            const size_t baseY = oy * stride_;

            for (size_t ox = 0; ox < outW; ++ox) {
                const size_t baseX = ox * stride_;

                double sum = 0.0;

                // PASSO 4: a "janela" -- percorremos todos os canais de
                // entrada e todas as posições dentro do kernel, multiplicando
                // CADA peso do kernel pelo pixel correspondente da entrada.
                // Esta é a "cada multiplicação da convolução" que
                // precisamos deixar explícita: são inChannels_ * kernelHeight_
                // * kernelWidth_ multiplicações somadas em UM ÚNICO número
                // de saída.
                for (size_t c = 0; c < inChannels_; ++c) {
                    for (size_t ky = 0; ky < kernelHeight_; ++ky) {
                        for (size_t kx = 0; kx < kernelWidth_; ++kx) {
                            // Pixel da entrada (já com padding) alinhado
                            // com a posição (ky, kx) do kernel, para o
                            // canal c, dentro da janela que começa em
                            // (baseY, baseX).
                            const double entradaPixel = padded(c, baseY + ky, baseX + kx);
                            const double pesoKernel = kernel(c, ky, kx);

                            sum += entradaPixel * pesoKernel;
                        }
                    }
                }

                // PASSO 5: soma o bias do filtro (uma vez só, depois de
                // somar todas as multiplicações da janela) e grava no
                // volume de saída.
                output(f, oy, ox) = sum + bias;
            }
        }
    }

    return output;
}

void Conv2D::zeroGradients() {
    for (Tensor& g : filterGradients_) {
        g.fill(0.0);
    }
    std::fill(biasGradients_.begin(), biasGradients_.end(), 0.0);
}

Tensor Conv2D::backward(const Tensor& gradOutput) {
    if (lastInputHeight_ == 0 && lastInputWidth_ == 0) {
        throw std::logic_error(
            "Conv2D::backward chamado antes de qualquer forward() -- "
            "não há entrada memorizada para calcular os gradientes.");
    }
    if (gradOutput.channels() != outChannels_) {
        throw std::invalid_argument(
            "Conv2D::backward : gradOutput não tem outChannels_ canais");
    }

    const size_t outH = gradOutput.height();
    const size_t outW = gradOutput.width();

    // Gradiente da entrada COM padding -- vamos recortar a borda só no
    // final (ver PASSO 3 na documentação de Conv2D.h). Nasce zerado:
    // cada posição só recebe contribuição quando alguma janela realmente
    // a tocou.
    Tensor gradPaddedInput(inChannels_, lastPaddedInput_.height(),
                            lastPaddedInput_.width(), 0.0);

    // Estes laços têm EXATAMENTE a mesma estrutura do forward() -- é
    // proposital: o backward "reexecuta" as mesmas janelas que o forward
    // visitou, só que em vez de LER a entrada para produzir a saída, ele
    // usa o gradiente da saída para ESPALHAR contribuições de volta para
    // a entrada e para os pesos.
    for (size_t f = 0; f < outChannels_; ++f) {
        const Tensor& kernel = filters_[f];
        Tensor& gradKernel = filterGradients_[f];

        for (size_t oy = 0; oy < outH; ++oy) {
            const size_t baseY = oy * stride_;

            for (size_t ox = 0; ox < outW; ++ox) {
                const size_t baseX = ox * stride_;

                // dL/dsaida(f,oy,ox) -- o "quanto essa posição de saída
                // precisa mudar" que chegou de cima.
                const double g = gradOutput(f, oy, ox);

                // GRADIENTE DO BIAS (item 1 da documentação): soma direta,
                // uma vez por posição de saída visitada.
                biasGradients_[f] += g;

                for (size_t c = 0; c < inChannels_; ++c) {
                    for (size_t ky = 0; ky < kernelHeight_; ++ky) {
                        for (size_t kx = 0; kx < kernelWidth_; ++kx) {
                            const double entradaPixel =
                                lastPaddedInput_(c, baseY + ky, baseX + kx);
                            const double pesoKernel = kernel(c, ky, kx);

                            // GRADIENTE DO PESO (item 2): acumula a
                            // contribuição desta janela -- o MESMO peso
                            // será revisitado em outras (oy,ox), e cada
                            // uma soma sua parte aqui (compartilhamento
                            // de pesos em ação).
                            gradKernel(c, ky, kx) += g * entradaPixel;

                            // GRADIENTE DA ENTRADA (item 3): espalha a
                            // contribuição desta janela de volta para a
                            // posição da entrada que ela leu. Se outra
                            // janela também tocar esta mesma posição
                            // (kernel maior que o stride), a próxima
                            // iteração deste laço externo vai SOMAR aqui
                            // de novo -- por isso '+='.
                            gradPaddedInput(c, baseY + ky, baseX + kx) += g * pesoKernel;
                        }
                    }
                }
            }
        }
    }

    // Descarta o gradiente calculado sobre a borda de padding (pixels
    // sintéticos, que não existiam na entrada real) e devolve só a parte
    // que corresponde à entrada original.
    return removePadding(gradPaddedInput, padding_, lastInputHeight_, lastInputWidth_);
}
