#pragma once

#include "Tensor.h"
#include "WeightInit.h"
#include <vector>
#include <cstddef>

// ============================================================================
//  CLASSE: Conv2D
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  Uma camada Densa (que veremos na Parte 5) conecta CADA neurônio de
//  entrada a CADA neurônio de saída. Para uma imagem 64x64x3, isso já são
//  12.288 conexões só na entrada — e a camada não sabe nada sobre a
//  estrutura espacial da imagem (ela trataria um pixel do canto superior
//  esquerdo exatamente como trataria um pixel do centro).
//
//  A camada Conv2D resolve isso de um jeito completamente diferente: em vez
//  de "olhar tudo de uma vez", ela desliza uma pequena janela de pesos
//  (o KERNEL, também chamado de FILTRO) sobre a imagem, uma região local de
//  cada vez, procurando um padrão específico (uma borda, uma textura, uma
//  quina). O MESMO kernel é reutilizado em toda a imagem — essa reutilização
//  de pesos (weight sharing) é o que torna a CNN muito mais eficiente que
//  uma Dense para dados com estrutura espacial, e é também o motivo de ela
//  conseguir reconhecer um padrão "não importa onde ele apareça" na imagem.
//
//  OS QUATRO CONCEITOS-CHAVE
//  ---------------------------
//
//  1) KERNEL / FILTRO
//     Um pequeno volume de pesos aprendíveis, de forma
//     (inChannels, kernelHeight, kernelWidth). Repare que ele tem a MESMA
//     profundidade (inChannels) que o volume de entrada — isso é
//     obrigatório, porque em cada posição o kernel faz um produto escalar
//     que soma sobre TODOS os canais de entrada simultaneamente.
//     Uma Conv2D tem, na verdade, VÁRIOS kernels (um por "filtro"); cada um
//     aprende a detectar um padrão diferente. O número de filtros vira o
//     número de canais (profundidade) do volume de SAÍDA.
//
//  2) STRIDE (passo)
//     De quantos em quantos pixels o kernel "pula" ao deslizar pela
//     imagem. stride=1 desliza pixel a pixel (janelas se sobrepõem muito).
//     stride=2 pula de 2 em 2 (janelas se sobrepõem menos, saída fica
//     menor e o cálculo é mais barato). Stride maior = menos detalhe
//     espacial preservado, mas processamento mais rápido.
//
//  3) PADDING (preenchimento)
//     Sem padding, cada aplicação do kernel "come" um pouco da borda da
//     imagem (um kernel 3x3 não consegue centralizar em cima do pixel
//     (0,0), porque parte da janela cairia fora da imagem). O padding
//     adiciona uma borda extra de ZEROS ao redor da entrada antes de
//     aplicar o kernel, para: (a) preservar informação da borda, que
//     participaria de menos janelas do que pixels centrais, e (b)
//     controlar o tamanho da saída (padding bem escolhido mantém a saída
//     do mesmo tamanho que a entrada — chamado de padding "same").
//
//  4) CÁLCULO DA SAÍDA (o que a camada realmente faz)
//     Para cada posição de saída (oy, ox) e cada filtro f, calculamos:
//
//         saida(f, oy, ox) = bias[f] +
//             soma sobre c, ky, kx de:
//                 entrada(c, oy*stride + ky, ox*stride + kx) * kernel_f(c, ky, kx)
//
//     Ou seja: pegamos uma "janela" da entrada do mesmo tamanho do kernel,
//     multiplicamos ELEMENTO A ELEMENTO com o kernel, e somamos tudo em um
//     único número. Repetimos isso deslizando a janela por toda a imagem,
//     para cada filtro. Essa é a "convolução" (tecnicamente, o termo
//     matematicamente correto para o que fazemos aqui é CORRELAÇÃO CRUZADA
//     -- a convolução "de verdade", como definida em processamento de
//     sinais, primeiro espelha o kernel 180 graus antes de multiplicar.
//     Bibliotecas de Deep Learning como PyTorch e TensorFlow também não
//     espelham o kernel -- elas chamam de "convolução" por convenção
//     histórica, mas implementam correlação cruzada, exatamente como
//     faremos aqui. Não faz diferença prática para o aprendizado, porque a
//     rede aprende os pesos de qualquer jeito; só vale saber o nome
//     correto).
//
//  FÓRMULA DO TAMANHO DA SAÍDA
//  -----------------------------
//  Para uma dimensão (altura OU largura) de tamanho D, kernel K, padding P
//  e stride S:
//
//      D_saida = floor( (D + 2*P - K) / S ) + 1
//
//  Intuição: (D + 2*P) é o tamanho da entrada já com o padding somado.
//  Subtraímos K porque a última posição válida do kernel é quando sua
//  borda direita/inferior encosta exatamente no fim da entrada. Dividimos
//  por S porque só contamos as posições que o stride realmente visita.
//  O "+1" conta a primeira posição (em oy=0/ox=0), que a divisão sozinha
//  não contaria.
//
//  BACKWARD -- a regra da cadeia aplicada ao COMPARTILHAMENTO DE PESOS
//  ------------------------------------------------------------------------
//  Agora que Dense já estabeleceu o mecanismo básico (Parte 5), podemos
//  reaproveitar a MESMA lógica aqui -- com uma complicação a mais: em uma
//  Dense, cada peso W_{ij} é usado em UM ÚNICO lugar da conta. Em uma
//  Conv2D, o MESMO peso do kernel (weight sharing) é reutilizado em TODAS
//  as posições (oy, ox) por onde a janela deslizou. Pela regra da cadeia,
//  quando uma variável influencia várias saídas, suas contribuições se
//  SOMAM -- exatamente como já vimos no PASSO 3 do backward de Dense
//  (dL/dx_j somando sobre todos os neurônios de saída que usavam x_j).
//  Aqui o mesmo princípio se aplica, só que ao peso do kernel em vez de à
//  entrada.
//
//  Usando a MESMA notação do forward (saida(f,oy,ox) = bias[f] + soma_{c,ky,kx}
//  entradaComPadding(c, oy*stride+ky, ox*stride+kx) * kernel_f(c,ky,kx)):
//
//  1) GRADIENTE DO BIAS: bias[f] aparece somado em TODA posição de saída
//     daquele filtro (oy,ox variando), então, como no PASSO 2 da Dense,
//     seu gradiente é a SOMA de todas as contribuições:
//
//         dL/dbias[f] = soma_{oy,ox} ( dL/dsaida(f,oy,ox) )
//
//  2) GRADIENTE DE CADA PESO DO KERNEL: kernel_f(c,ky,kx) é multiplicado
//     por entradaComPadding(c, oy*stride+ky, ox*stride+kx) em CADA posição
//     de saída (oy,ox) -- é isso que "compartilhamento de pesos" significa
//     na prática. Logo, seu gradiente SOMA a contribuição de cada uma
//     dessas posições (comparar com o PASSO 1 da Dense, que não tinha essa
//     soma porque lá cada peso só aparecia em um lugar):
//
//         dL/dkernel_f(c,ky,kx) = soma_{oy,ox} (
//             dL/dsaida(f,oy,ox) * entradaComPadding(c, oy*stride+ky, ox*stride+kx)
//         )
//
//  3) GRADIENTE DA ENTRADA: o caso mais delicado. Uma posição
//     entradaComPadding(c,y,x) pode ter participado de VÁRIAS janelas de
//     saída diferentes (quando o kernel é maior que o stride, janelas
//     vizinhas se sobrepõem). A regra da cadeia manda somar TODAS essas
//     contribuições:
//
//         dL/dentradaComPadding(c,y,x) = soma sobre (f,oy,ox,ky,kx) tais que
//             y = oy*stride+ky e x = ox*stride+kx, de:
//             dL/dsaida(f,oy,ox) * kernel_f(c,ky,kx)
//
//     Em vez de "procurar", para cada (c,y,x), quais (oy,ox,ky,kx) batem
//     com ele (o que exigiria resolver a equação acima), fazemos o
//     caminho inverso, muito mais simples de programar: percorremos
//     TODAS as janelas (f,oy,ox,ky,kx) -- exatamente como no forward -- e,
//     para cada uma, ACRESCENTAMOS sua contribuição na posição
//     (c, oy*stride+ky, ox*stride+kx) do gradiente de entrada. Esse padrão
//     de "espalhar e somar" (scatter-add) é o mesmo, matematicamente, de
//     "deslizar o kernel ao contrário" sobre o gradiente de saída -- é por
//     isso que esta operação costuma ser chamada de "convolução
//     transposta" em outras bibliotecas.
//
//     Por fim, como o volume usado no forward tinha padding, o gradiente
//     calculado acima também tem esse padding a mais. Como o padding era
//     só zeros SINTÉTICOS (não vieram de nenhuma camada anterior de
//     verdade), simplesmente RECORTAMOS a borda antes de devolver --
//     ninguém "a montante" precisa do gradiente de um pixel que nunca
//     existiu de verdade.
//
// ============================================================================

class Conv2D {
public:
    // inChannels/outChannels: profundidade de entrada e número de filtros
    // (= profundidade de saída). kernelHeight/kernelWidth: tamanho de cada
    // filtro. stride: passo do deslizamento. padding: borda de zeros
    // adicionada antes de aplicar os filtros.
    Conv2D(size_t inChannels, size_t outChannels,
           size_t kernelHeight, size_t kernelWidth,
           size_t stride = 1, size_t padding = 0);

    // Executa a convolução: recebe um volume (inChannels, H, W) e devolve
    // um volume (outChannels, H', W'), onde H'/W' seguem a fórmula acima.
    // Não-const: guarda a entrada JÁ COM PADDING (lastPaddedInput_) e a
    // forma original da entrada -- o backward precisa de ambas (ver PASSOS
    // 2 e 3 na documentação acima).
    Tensor forward(const Tensor& input);

    // Backward: recebe dL/dsaida (mesma forma da saída do último forward)
    // e devolve dL/dentrada (mesma forma da ENTRADA ORIGINAL, sem padding,
    // do último forward). Acumula dL/dfiltro e dL/dbias internamente,
    // exatamente como Dense::backward acumula dL/dW e dL/db -- ver
    // zeroGradients() abaixo.
    Tensor backward(const Tensor& gradOutput);

    // Zera os gradientes acumulados de filtros e biases. Mesma lógica e
    // mesmo motivo de Dense::zeroGradients() -- chamar no início de cada
    // novo mini-batch, antes do primeiro backward().
    void zeroGradients();

    // Calcula a forma da saída SEM rodar forward -- útil para montar a
    // arquitetura da rede inteira antes de qualquer dado real passar por
    // ela (por exemplo, para saber com que tamanho de vetor a camada Dense
    // seguinte deve ser criada).
    size_t outputHeight(size_t inputHeight) const;
    size_t outputWidth(size_t inputWidth) const;

    size_t inChannels()   const { return inChannels_; }
    size_t outChannels()  const { return outChannels_; }
    size_t kernelHeight() const { return kernelHeight_; }
    size_t kernelWidth()  const { return kernelWidth_; }
    size_t stride()       const { return stride_; }
    size_t padding()      const { return padding_; }

    // Acesso aos parâmetros aprendíveis. Serão usados pelo Optimizer
    // (Parte 6) para atualizar os pesos a cada passo de treinamento.
    std::vector<Tensor>& filters() { return filters_; }
    const std::vector<Tensor>& filters() const { return filters_; }
    std::vector<double>& biases() { return biases_; }
    const std::vector<double>& biases() const { return biases_; }

    // Acesso aos gradientes acumulados -- usado pelo Optimizer (Parte 6)
    // e pela NeuralNetwork (Parte 8) para escalar os gradientes de um
    // mini-batch -- por isso as duas versões, const e não-const.
    std::vector<Tensor>& filterGradients() { return filterGradients_; }
    const std::vector<Tensor>& filterGradients() const { return filterGradients_; }
    std::vector<double>& biasGradients() { return biasGradients_; }
    const std::vector<double>& biasGradients() const { return biasGradients_; }

    // Inicialização PROVISÓRIA: valores pequenos e uniformes, mantida
    // apenas para comparação/depuração -- a partir da Parte 7, use
    // initializeWeightsHe() ou initializeWeightsXavier() (implementadas
    // em Conv2D.cpp), que têm justificativa estatística de verdade
    // (ver WeightInit.h).
    void initializeWeightsPlaceholder(unsigned seed = 42);

    // He Initialization -- use quando esta Conv2D for seguida de ReLU
    // (o caso de toda Conv2D neste projeto). fan_in/fan_out calculados a
    // partir das dimensões do kernel, ver implementação e WeightInit.h.
    void initializeWeightsHe(unsigned seed = 42);

    // Xavier Initialization -- disponível para o caso (menos comum neste
    // projeto) de uma Conv2D não seguida de ReLU.
    void initializeWeightsXavier(unsigned seed = 42);

private:
    size_t inChannels_;
    size_t outChannels_;
    size_t kernelHeight_;
    size_t kernelWidth_;
    size_t stride_;
    size_t padding_;

    // Um Tensor por filtro. Cada um tem forma (inChannels_, kernelHeight_,
    // kernelWidth_). Reaproveitar a classe Tensor aqui -- em vez de
    // inventar uma estrutura "Kernel" nova -- é possível porque um filtro
    // NADA MAIS É que um pequeno volume 3D, exatamente como definimos
    // Tensor para representar.
    std::vector<Tensor> filters_;

    // Um bias (viés) por filtro: um único número somado a TODAS as
    // posições de saída daquele filtro, depois da soma ponderada. Permite
    // que a rede desloque a ativação de um filtro inteiro para cima ou
    // para baixo, independentemente da entrada.
    std::vector<double> biases_;

    // Cache do último forward() -- necessário para o backward (ver PASSOS
    // 2 e 3 na documentação acima). Guardamos a entrada JÁ COM padding
    // aplicado (para não recalcular), e a altura/largura ORIGINAIS (sem
    // padding) da entrada, para sabermos quanto "recortar" ao final do
    // backward.
    Tensor lastPaddedInput_;
    size_t lastInputHeight_ = 0;
    size_t lastInputWidth_ = 0;

    // Gradientes acumulados -- mesma forma de filters_/biases_
    // respectivamente. Ver Conv2D::zeroGradients().
    std::vector<Tensor> filterGradients_;
    std::vector<double> biasGradients_;

    // Cria uma cópia do tensor de entrada com uma borda extra de zeros de
    // 'padding' pixels de cada lado (em cima, embaixo, esquerda, direita).
    // Se padding == 0, devolve uma cópia idêntica (sem borda).
    static Tensor applyPadding(const Tensor& input, size_t padding);

    // Caminho inverso de applyPadding: recorta a borda de 'padding'
    // pixels, devolvendo um tensor com a forma (originalHeight,
    // originalWidth). Usado no PASSO 3 do backward, para descartar o
    // gradiente calculado sobre os pixels de padding (que eram sintéticos).
    static Tensor removePadding(const Tensor& padded, size_t padding,
                                 size_t originalHeight, size_t originalWidth);
};
