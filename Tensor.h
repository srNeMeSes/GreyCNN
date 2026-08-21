#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>
#include <random>
#include <iostream>
#include <sstream>

// ============================================================================
//  CLASSE: Tensor
// ============================================================================
//
//  PARA QUE ELA SERVE
//  -------------------
//  Em uma CNN, os dados nunca são "só números soltos". Eles têm uma FORMA
//  (shape) com significado:
//
//      - Uma imagem RGB é um volume 3D:  (canais=3, altura, largura)
//      - A saída de uma Conv2D também é um volume 3D: (mapas_de_ativação, H, W)
//      - Um vetor de pesos de uma camada Dense é, na prática, um Tensor
//        com channels=1, height=1, width=N.
//
//  Em vez de criar uma classe "Vector", outra "Matrix" e outra "Volume3D"
//  totalmente separadas, este projeto usa UMA ÚNICA estrutura de dados — o
//  Tensor — para representar tudo isso. Um vetor é só um tensor "achatado"
//  (channels=1, height=1). Uma matriz é um tensor com channels=1. Isso
//  simplifica MUITO o resto do código: Conv2D, Pooling, Dense e Flatten
//  conversam todos na mesma "língua".
//
//  COMO OS DADOS SÃO ARMAZENADOS NA MEMÓRIA (muito importante)
//  -------------------------------------------------------------
//  A tentação natural é usar algo como:
//
//      std::vector<std::vector<std::vector<double>>> dados;
//
//  Isso FUNCIONA, mas é ruim para aprendizado e para desempenho, porque:
//
//    1) Cada std::vector interno é alocado em um pedaço de memória diferente,
//       espalhado pelo heap. Não há garantia de que os dados fiquem "juntos"
//       fisicamente na RAM.
//    2) Isso destrói a "localidade de cache": a CPU gosta de ler memória em
//       blocos contíguos. Quando os dados estão espalhados, cada acesso pode
//       gerar um "cache miss" (a CPU precisa ir buscar na RAM, que é MUITO
//       mais lenta que o cache).
//    3) Multiplica a quantidade de alocações dinâmicas (uma para cada
//       "linha" e "coluna" de vetores aninhados), o que é caro.
//
//  A solução usada aqui é o padrão conhecido como "tensor plano" (flat
//  tensor): guardamos TODOS os elementos em um único std::vector<double>
//  contíguo, e calculamos manualmente qual posição desse vetor corresponde
//  a uma coordenada lógica (canal, y, x). Essa é exatamente a técnica usada
//  por bibliotecas reais como PyTorch e NumPy internamente (embora elas
//  sejam muito mais sofisticadas, com strides configuráveis etc).
//
//  A fórmula de indexação usada é "row-major" (ordem de linha), organizada
//  por canal:
//
//      index(c, y, x) = c * (height * width) + y * width + x
//
//  Pense assim: o buffer é dividido em "fatias" (uma por canal). Dentro de
//  cada fatia, os dados são guardados linha por linha (como uma imagem é
//  lida: da esquerda para a direita, de cima para baixo).
//
//  Exemplo concreto para um tensor (channels=2, height=2, width=3):
//
//      Canal 0:              Canal 1:
//      [ a  b  c ]            [ g  h  i ]
//      [ d  e  f ]            [ j  k  l ]
//
//  Em memória, isso fica armazenado assim, em um único vetor contíguo:
//
//      [ a, b, c, d, e, f, g, h, i, j, k, l ]
//        <-- canal 0 (2x3=6) --><-- canal 1 (2x3=6) -->
//
//  index(0, 1, 2) -> elemento 'f' -> 0*(2*3) + 1*3 + 2 = 5  (correto: 'f'
//  está na posição 5, contando do zero: a=0,b=1,c=2,d=3,e=4,f=5). Confira!
//
// ============================================================================

class Tensor {
public:
    // Cria um tensor "vazio" (0x0x0). Útil como valor padrão antes de
    // atribuir uma forma de verdade.
    Tensor();

    // Cria um tensor com a forma (channels, height, width), com todos os
    // elementos inicializados com 'initialValue'. Por padrão, 0.0 — o
    // equivalente a um volume "zerado", útil como ponto de partida para
    // acumular somas (como fazemos na convolução).
    Tensor(size_t channels, size_t height, size_t width, double initialValue = 0.0);

    // --------------------------------------------------------------
    // ACESSO AOS ELEMENTOS
    // --------------------------------------------------------------
    // at(c, y, x) faz verificação de limites (lança exceção se (c,y,x)
    // estiver fora da forma do tensor). Use durante o desenvolvimento e
    // depuração — é mais lento, mas evita bugs silenciosos de memória.
    double& at(size_t c, size_t y, size_t x);
    const double& at(size_t c, size_t y, size_t x) const;

    // operator() faz o MESMO acesso, mas SEM checagem de limites (mais
    // rápido). Internamente, as camadas (Conv2D, Pooling...) usam esta
    // versão nos laços de treinamento, depois que a lógica já foi validada
    // com at() durante os testes.
    double operator()(size_t c, size_t y, size_t x) const;
    double& operator()(size_t c, size_t y, size_t x);

    // --------------------------------------------------------------
    // FORMA (SHAPE)
    // --------------------------------------------------------------
    size_t channels() const { return channels_; }
    size_t height()   const { return height_; }
    size_t width()    const { return width_; }
    size_t size()     const { return data_.size(); } // total de elementos

    // --------------------------------------------------------------
    // INICIALIZAÇÃO DE VALORES
    // --------------------------------------------------------------
    // Preenche todo o tensor com um único valor (ex.: zerar gradientes).
    void fill(double value);

    // Inicialização uniforme: cada elemento recebe um valor aleatório
    // sorteado uniformemente no intervalo [low, high]. Será usada mais
    // adiante para implementar Xavier/He Initialization (Parte de
    // Inicialização de Pesos), onde 'low' e 'high' são calculados a partir
    // do número de conexões de entrada/saída da camada.
    void randomizeUniform(double low, double high, unsigned seed = std::random_device{}());

    // Inicialização normal (gaussiana): cada elemento é sorteado de uma
    // distribuição Normal(mean, stddev). Também será reaproveitada por
    // Xavier/He Initialization (existem variantes uniformes e normais de
    // ambas as técnicas).
    void randomizeNormal(double mean, double stddev, unsigned seed = std::random_device{}());

    // --------------------------------------------------------------
    // OPERAÇÕES ARITMÉTICAS
    // --------------------------------------------------------------
    // Estas operações serão a base do Otimizador (SGD/Momentum) mais
    // adiante: atualizar pesos é, no fundo, "peso = peso - taxa*gradiente",
    // ou seja, soma e multiplicação por escalar aplicadas elemento a
    // elemento (element-wise).
    Tensor operator+(const Tensor& other) const;
    Tensor& operator+=(const Tensor& other);
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(double scalar) const;
    Tensor& operator*=(double scalar);

    // Produto de HADAMARD: multiplicação ELEMENTO A ELEMENTO entre dois
    // tensores de mesma forma (this[i] * other[i], para cada i) --
    // diferente de multiplicação matricial. Não é usado pelas Partes 1-7,
    // mas passa a ser necessário na Parte 8: ao encadear várias camadas
    // Conv2D+ReLU dentro de NeuralNetwork::backward(), o gradiente que
    // "vem de depois" (dL/da, um Tensor 3D inteiro) precisa ser combinado
    // POSIÇÃO A POSIÇÃO com a derivada local da ReLU (também um Tensor 3D
    // da mesma forma) -- exatamente o mesmo papel que a multiplicação
    // escalar-a-escalar já cumpria nos testes de Dense->ReLU->Dense da
    // Parte 5, só que agora sobre um volume inteiro em vez de um vetor.
    Tensor hadamard(const Tensor& other) const;

    // --------------------------------------------------------------
    // FLATTEN (achatamento) e RECONSTRUÇÃO
    // --------------------------------------------------------------
    // Converte o tensor 3D em um vetor 1D simples. Isso é EXATAMENTE o que
    // a camada Flatten fará entre a parte convolucional e a parte Dense da
    // rede: uma Dense não entende "largura x altura x canais", ela só
    // entende "um vetor de N números". Como o buffer já é contíguo e
    // row-major, o "achatamento" é, na verdade, apenas uma cópia direta —
    // não precisamos reordenar nada, o que reforça por que este layout de
    // memória foi escolhido desde o início.
    std::vector<double> toVector() const;

    // Caminho inverso: reconstrói um tensor 3D a partir de um vetor 1D e de
    // uma forma alvo. Usado, por exemplo, ao propagar o gradiente de volta
    // da primeira camada Dense para a última camada convolucional durante o
    // backpropagation (o gradiente "desachatado").
    static Tensor fromVector(const std::vector<double>& v, size_t channels, size_t height, size_t width);

    // --------------------------------------------------------------
    // DEPURAÇÃO
    // --------------------------------------------------------------
    // Imprime o tensor de forma legível, canal por canal, linha por linha.
    // Muito útil para conferir "na mão" se uma convolução ou um pooling
    // deu o resultado esperado em exemplos pequenos.
    void print(std::ostream& os = std::cout) const;

    // --------------------------------------------------------------
    // ACESSO AO BUFFER BRUTO
    // --------------------------------------------------------------
    // Dá acesso direto ao std::vector<double> interno. As camadas mais
    // "pesadas" (Conv2D, Dense, Optimizer) usam isso para escrever laços
    // manuais bem otimizados sem repetir o cálculo de índice a cada acesso.
    std::vector<double>& raw() { return data_; }
    const std::vector<double>& raw() const { return data_; }

private:
    size_t channels_;
    size_t height_;
    size_t width_;
    std::vector<double> data_; // buffer 1D contíguo — ver explicação acima

    // Converte uma coordenada lógica (c, y, x) na posição real dentro do
    // buffer 1D. Esta é a única função que "sabe" como o tensor está
    // organizado na memória — todo o resto da classe depende dela, o que
    // significa que, se um dia quisermos mudar o layout (por exemplo, para
    // "channels-last" como em TensorFlow), só esta função precisaria mudar.
    size_t index(size_t c, size_t y, size_t x) const {
        return c * (height_ * width_) + y * width_ + x;
    }

    // Confere se (c,y,x) está dentro da forma do tensor. Lança
    // std::out_of_range com uma mensagem descritiva se não estiver —
    // preferimos falhar alto e claro a silenciosamente corromper memória.
    void checkBounds(size_t c, size_t y, size_t x) const;
};
