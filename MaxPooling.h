#pragma once

#include "Tensor.h"
#include <limits>
#include <stdexcept>
#include <sstream>

// ============================================================================
//  CLASSE: MaxPooling
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  Depois de uma Conv2D, o volume de ativações costuma ser grande (muitos
//  canais, e ainda com boa resolução espacial). MaxPooling reduz a altura e
//  a largura do volume (mantendo o número de canais igual), preservando
//  apenas o valor MAIS FORTE de cada pequena região. A ideia por trás disso:
//
//    1) REDUÇÃO DE CUSTO: menos números para as camadas seguintes
//       processarem (menos memória, menos multiplicações).
//    2) INVARIÂNCIA A PEQUENOS DESLOCAMENTOS: se o "padrão" que um filtro
//       da Conv2D detecta aparece um ou dois pixels para o lado, o valor
//       máximo da região ainda captura essa ativação -- a rede fica menos
//       sensível a pequenas translações do objeto na imagem.
//    3) DESTAQUE DO SINAL MAIS FORTE: em uma região, o pixel de maior
//       ativação é, em geral, o que mais fortemente indica a presença do
//       padrão que o filtro está procurando; os demais valores da região
//       são, em certo sentido, "redundantes" para essa decisão.
//
//  COMO FUNCIONA (o cálculo)
//  ----------------------------
//  MaxPooling desliza uma janela (poolHeight x poolWidth) pelo volume de
//  entrada, EXATAMENTE como a Conv2D desliza um kernel -- só que, em vez de
//  multiplicar por pesos aprendíveis e somar, aqui apenas pegamos o MAIOR
//  valor dentro da janela:
//
//      saida(c, oy, ox) = max sobre (py, px) de entrada(c, oy*stride+py, ox*stride+px)
//
//  Repare que não há pesos aprendíveis nesta camada -- ela não "aprende"
//  nada, apenas resume a informação que já existe.
//
//  Diferente da Conv2D, aqui NÃO usamos padding (não faria sentido inventar
//  bordas de zero para "resumir" um valor máximo -- zero poderia virar
//  artificialmente o "vencedor" de uma região onde todos os valores reais
//  são negativos). Por isso a fórmula do tamanho de saída não tem o termo
//  de padding:
//
//      D_saida = floor( (D - tamanhoJanela) / stride ) + 1
//
//  Na configuração mais comum (e a que usaremos no resto do projeto),
//  poolHeight = poolWidth = stride = 2: a janela NÃO se sobrepõe (cada
//  pixel de entrada participa de exatamente uma janela), e a saída fica
//  com metade da altura e metade da largura da entrada.
//
//  POR QUE GUARDAMOS A POSIÇÃO DO MÁXIMO (argmax)
//  --------------------------------------------------
//  O forward() desta camada não é 'const' -- ele guarda, para cada posição
//  de saída, EM QUE POSIÇÃO da entrada estava o valor máximo escolhido
//  (isso é chamado de "argmax": o argumento, ou posição, que maximiza a
//  função). Isso ainda não é usado nesta parte, mas antecipa o backward:
//  quando o gradiente chegar de volta durante o treinamento, ele deve ser
//  encaminhado SOMENTE para a posição que originou o valor máximo -- as
//  outras posições da janela não influenciaram a saída, então não recebem
//  gradiente nenhum (o gradiente delas será zero). Guardar o argmax agora
//  economiza ter que redescobrir, no backward, qual posição "venceu".
//
//  O BACKWARD (agora implementado)
//  -----------------------------------
//  Comparando com a Dense (Parte 5): lá, cada saída dependia de TODAS as
//  entradas (por isso a soma no PASSO 3 do backward de Dense). Aqui é o
//  oposto extremo -- cada saída depende de UMA ÚNICA entrada (a vencedora
//  do argmax); as outras (poolHeight*poolWidth - 1) posições da janela
//  simplesmente não têm efeito nenhum sobre saida(c,oy,ox), então, pela
//  regra da cadeia, dz/dessas_posições = 0, e portanto o gradiente que
//  recebem também é 0. Não há pesos aqui, então não há dL/dW nem dL/db --
//  só precisamos devolver dL/dentrada, "roteando" cada valor de
//  gradOutput(c,oy,ox) de volta para a posição (argmaxY, argmaxX) que
//  guardamos no forward, e deixando ZERO em todas as demais posições.
//  Usamos '+=' (soma, não atribuição) ao escrever no gradiente de entrada
//  porque, se a janela tiver sobreposição (stride < poolHeight/poolWidth),
//  uma mesma posição de entrada pode ser o argmax de MAIS DE UMA janela de
//  saída, e nesse caso as contribuições devem se acumular -- exatamente
//  como fizemos no PASSO 1 do backward de Dense.
//
// ============================================================================

class MaxPooling {
public:
    // poolHeight/poolWidth: tamanho da janela de pooling. stride: passo do
    // deslizamento (o valor mais comum e usado neste projeto é
    // stride == poolHeight == poolWidth, ou seja, janelas lado a lado sem
    // sobreposição).
    MaxPooling(size_t poolHeight, size_t poolWidth, size_t stride)
        : poolHeight_(poolHeight), poolWidth_(poolWidth), stride_(stride) {
        if (stride_ == 0) {
            throw std::invalid_argument("MaxPooling: stride não pode ser zero");
        }
    }

    size_t outputHeight(size_t inputHeight) const {
        if (inputHeight < poolHeight_) {
            throw std::invalid_argument("MaxPooling: altura de entrada menor que a janela");
        }
        return (inputHeight - poolHeight_) / stride_ + 1;
    }

    size_t outputWidth(size_t inputWidth) const {
        if (inputWidth < poolWidth_) {
            throw std::invalid_argument("MaxPooling: largura de entrada menor que a janela");
        }
        return (inputWidth - poolWidth_) / stride_ + 1;
    }

    // Executa o max pooling. Não-const: guarda o argmax de cada janela
    // (ver explicação acima) para uso futuro no backward.
    Tensor forward(const Tensor& input) {
        const size_t channels = input.channels();
        const size_t outH = outputHeight(input.height());
        const size_t outW = outputWidth(input.width());

        Tensor output(channels, outH, outW);

        // Reaproveitamos a própria classe Tensor para guardar as
        // coordenadas do argmax -- um "Tensor de índices" na prática,
        // mesmo ele guardando 'double' por baixo (índices pequenos são
        // representados exatamente em ponto flutuante, sem perda).
        lastArgmaxY_ = Tensor(channels, outH, outW);
        lastArgmaxX_ = Tensor(channels, outH, outW);

        lastInputChannels_ = channels;
        lastInputHeight_ = input.height();
        lastInputWidth_ = input.width();

        for (size_t c = 0; c < channels; ++c) {
            for (size_t oy = 0; oy < outH; ++oy) {
                const size_t baseY = oy * stride_;
                for (size_t ox = 0; ox < outW; ++ox) {
                    const size_t baseX = ox * stride_;

                    double melhorValor = -std::numeric_limits<double>::infinity();
                    size_t melhorY = baseY;
                    size_t melhorX = baseX;

                    // Percorre a janela poolHeight_ x poolWidth_ procurando
                    // o maior valor -- e ONDE ele está, não só quanto vale.
                    for (size_t py = 0; py < poolHeight_; ++py) {
                        for (size_t px = 0; px < poolWidth_; ++px) {
                            const size_t y = baseY + py;
                            const size_t x = baseX + px;
                            const double valor = input(c, y, x);
                            if (valor > melhorValor) {
                                melhorValor = valor;
                                melhorY = y;
                                melhorX = x;
                            }
                        }
                    }

                    output(c, oy, ox) = melhorValor;
                    lastArgmaxY_(c, oy, ox) = static_cast<double>(melhorY);
                    lastArgmaxX_(c, oy, ox) = static_cast<double>(melhorX);
                }
            }
        }

        return output;
    }

    // Acesso ao cache de argmax -- usado internamente por backward(), e
    // exposto aqui também para fins de depuração/teste.
    const Tensor& lastArgmaxY() const { return lastArgmaxY_; }
    const Tensor& lastArgmaxX() const { return lastArgmaxX_; }
    size_t lastInputChannels() const { return lastInputChannels_; }
    size_t lastInputHeight() const { return lastInputHeight_; }
    size_t lastInputWidth() const { return lastInputWidth_; }

    // Backward: recebe dL/dsaida (mesma forma da saída do último forward)
    // e devolve dL/dentrada (mesma forma da entrada do último forward).
    // Ver a explicação completa da lógica de "roteamento" no comentário
    // no topo da classe.
    Tensor backward(const Tensor& gradOutput) const {
        if (lastInputChannels_ == 0) {
            throw std::logic_error(
                "MaxPooling::backward chamado antes de qualquer forward().");
        }
        if (gradOutput.channels() != lastArgmaxY_.channels() ||
            gradOutput.height() != lastArgmaxY_.height() ||
            gradOutput.width() != lastArgmaxY_.width()) {
            throw std::invalid_argument(
                "MaxPooling::backward : gradOutput não tem a forma da última saída");
        }

        // Nasce todo zerado -- é exatamente isso que representa "esta
        // posição não influenciou a saída, então seu gradiente é zero".
        Tensor gradInput(lastInputChannels_, lastInputHeight_, lastInputWidth_, 0.0);

        const size_t channels = gradOutput.channels();
        const size_t outH = gradOutput.height();
        const size_t outW = gradOutput.width();

        for (size_t c = 0; c < channels; ++c) {
            for (size_t oy = 0; oy < outH; ++oy) {
                for (size_t ox = 0; ox < outW; ++ox) {
                    // Recupera ONDE, na entrada, estava o valor vencedor
                    // desta janela (guardado durante o forward).
                    const size_t y = static_cast<size_t>(lastArgmaxY_(c, oy, ox));
                    const size_t x = static_cast<size_t>(lastArgmaxX_(c, oy, ox));

                    // Todo o gradiente desta posição de saída vai INTEIRO
                    // para a posição vencedora -- nenhuma fração fica para
                    // as demais posições da janela (elas recebem 0,
                    // implicitamente, por nunca serem tocadas aqui).
                    gradInput(c, y, x) += gradOutput(c, oy, ox);
                }
            }
        }

        return gradInput;
    }

private:
    size_t poolHeight_;
    size_t poolWidth_;
    size_t stride_;

    // Cache do último forward() -- ver explicação da seção "argmax" acima.
    Tensor lastArgmaxY_;
    Tensor lastArgmaxX_;
    size_t lastInputChannels_ = 0;
    size_t lastInputHeight_ = 0;
    size_t lastInputWidth_ = 0;
};
