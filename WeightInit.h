#pragma once

#include "Tensor.h"
#include <cmath>
#include <cstddef>

// ============================================================================
//  NAMESPACE: WeightInit -- Xavier (Glorot) e He Initialization
// ============================================================================
//
//  POR QUE A INICIALIZAÇÃO "PLACEHOLDER" (uniforme em [-0.1, 0.1]) NÃO BASTA
//  ----------------------------------------------------------------------------
//  Desde a Parte 2, usamos randomizeUniform(-0.1, 0.1, seed) só para os
//  testes funcionarem. Isso ignora completamente O TAMANHO da camada, e
//  isso importa por um motivo estatístico concreto:
//
//  Considere uma camada Dense com n entradas, z = soma_{i=1}^{n}(w_i * x_i).
//  Se cada w_i e cada x_i forem independentes, com média 0, e variância
//  Var(w) e Var(x) respectivamente, então (uma propriedade básica de
//  variância de somas de variáveis independentes):
//
//      Var(z) = n * Var(w) * Var(x)
//
//  Ou seja, a variância da SAÍDA cresce PROPORCIONALMENTE ao número de
//  entradas n, a menos que compensemos isso na escolha de Var(w). Se
//  Var(w) for uma constante fixa (como nosso placeholder [-0.1,0.1] dá),
//  quanto MAIOR a camada, MAIOR a variância de z -- em uma rede com várias
//  camadas grandes empilhadas, isso faz as ativações "explodirem"
//  (crescerem sem controle) camada após camada. Se Var(w) for pequena
//  demais, o efeito é o oposto: ativações "somem" (encolhem para perto de
//  zero) -- em ambos os casos, o sinal de gradiente que passa pela rede
//  durante o backward fica descalibrado, e o treinamento fica lento ou
//  instável. A ideia central de Xavier e He é escolher Var(w) EM FUNÇÃO do
//  tamanho da camada, para manter a variância de z aproximadamente
//  constante conforme os dados atravessam a rede.
//
//  "FAN-IN" E "FAN-OUT"
//  -----------------------
//  fan_in = número de conexões que CHEGAM a cada neurônio/filtro de saída
//  (para Dense, é simplesmente inputSize; para Conv2D, é
//  inChannels * kernelHeight * kernelWidth, porque é essa a quantidade de
//  multiplicações somadas para produzir CADA valor de saída).
//  fan_out = número de conexões que SAEM de cada entrada, na direção
//  contrária (para Dense, outputSize; para Conv2D,
//  outChannels * kernelHeight * kernelWidth).
//
//  ================================================================
//  XAVIER / GLOROT INITIALIZATION
//  ================================================================
//  Pensada para ativações SIMÉTRICAS em torno de zero (Sigmoid, Tanh).
//  A ideia: escolher Var(w) que equilibre TANTO a variância de saída no
//  forward (que depende de fan_in, como derivamos acima) QUANTO a
//  variância do gradiente no backward (que, por um argumento simétrico
//  --dL/dx é uma soma de fan_out termos, ver PASSO 3 do backward de Dense
//  na Parte 5-- depende de fan_out). A escolha de compromisso usada por
//  Xavier é a média dos dois:
//
//      Var(w) = 2 / (fan_in + fan_out)
//
//  Para uma distribuição UNIFORME em [-limite, limite], sabemos (de
//  estatística básica) que Var(Uniforme(-a,a)) = a^2/3. Igualando:
//
//      a^2/3 = 2/(fan_in+fan_out)  =>  a^2 = 6/(fan_in+fan_out)
//      =>  a = sqrt( 6 / (fan_in + fan_out) )
//
//  É essa raiz que aparece na fórmula clássica de Xavier Uniform. Para a
//  variante NORMAL, usamos diretamente o desvio padrão que dá a variância
//  desejada: stddev = sqrt(2/(fan_in+fan_out)) (sem o fator 3, porque não
//  há a conversão "variância de uniforme para largura do intervalo").
//
//  ================================================================
//  HE INITIALIZATION
//  ================================================================
//  Pensada especificamente para ReLU -- a ativação padrão das camadas
//  escondidas neste projeto (Parte 4). A ReLU zera TODA entrada negativa;
//  para uma distribuição de z simétrica em torno de zero, isso significa
//  que, em média, METADE dos valores pós-ReLU são exatamente 0. Isso
//  reduz a variância "útil" que chega à próxima camada pela metade
//  (E[relu(z)^2] ≈ Var(z)/2 quando z é simétrico em torno de 0 -- a
//  metade negativa, que viraria variância, é simplesmente descartada).
//  Para COMPENSAR essa perda e manter a variância efetiva constante
//  entre camadas, He propõe DOBRAR a variância-alvo do peso em relação ao
//  que o argumento do fan-in isolado (sem a correção Xavier/fan-out)
//  sugeriria:
//
//      Var(w) = 2 / fan_in
//
//  (repare que He usa só fan_in, não a média com fan_out como Xavier --
//  o foco de He é especificamente preservar a variância no FORWARD
//  através de camadas ReLU, não balancear forward e backward).
//
//  Para a variante uniforme: a^2/3 = 2/fan_in => a = sqrt(6/fan_in).
//  Para a variante normal: stddev = sqrt(2/fan_in).
//
//  ================================================================
//  QUANDO USAR CADA UMA (convenção adotada neste projeto)
//  ================================================================
//  - He: em TODA camada (Conv2D ou Dense) seguida de ReLU -- ou seja,
//    todas as camadas escondidas da rede.
//  - Xavier: na última camada Dense, cuja saída (logits) alimenta a
//    Softmax, não uma ReLU -- o argumento de "compensar a metade
//    descartada pela ReLU" não se aplica aqui, então usamos o
//    equilíbrio mais geral de Xavier.
//  Esta não é uma regra matematicamente rígida e universal (a escolha da
//  última camada, em particular, varia entre implementações reais), mas
//  é uma convenção defensável e amplamente usada -- e o que importa para
//  este projeto é que você entenda o RACIOCÍNIO por trás da escolha, não
//  decore uma tabela.
//
// ============================================================================

namespace WeightInit {

inline void xavierUniform(Tensor& weights, size_t fanIn, size_t fanOut, unsigned seed) {
    const double limite = std::sqrt(6.0 / static_cast<double>(fanIn + fanOut));
    weights.randomizeUniform(-limite, limite, seed);
}

inline void xavierNormal(Tensor& weights, size_t fanIn, size_t fanOut, unsigned seed) {
    const double desvioPadrao = std::sqrt(2.0 / static_cast<double>(fanIn + fanOut));
    weights.randomizeNormal(0.0, desvioPadrao, seed);
}

inline void heUniform(Tensor& weights, size_t fanIn, unsigned seed) {
    const double limite = std::sqrt(6.0 / static_cast<double>(fanIn));
    weights.randomizeUniform(-limite, limite, seed);
}

inline void heNormal(Tensor& weights, size_t fanIn, unsigned seed) {
    const double desvioPadrao = std::sqrt(2.0 / static_cast<double>(fanIn));
    weights.randomizeNormal(0.0, desvioPadrao, seed);
}

} // namespace WeightInit
