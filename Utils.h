#pragma once

#include <vector>
#include <cstddef>
#include <stdexcept>

// ============================================================================
//  NAMESPACE: Utils
// ============================================================================
//
//  Pequenas funções auxiliares, gerais o bastante para não pertencerem a
//  nenhuma classe específica.
// ============================================================================

namespace Utils {

// Devolve o ÍNDICE do maior valor em 'valores' -- usado para transformar
// o vetor de probabilidades que a Softmax devolve (ex.: [0.12, 0.88]) na
// CLASSE prevista pela rede (nesse exemplo, índice 1). Em caso de empate
// exato, devolve o primeiro índice encontrado.
inline size_t argmax(const std::vector<double>& valores) {
    if (valores.empty()) {
        throw std::invalid_argument("Utils::argmax : vetor vazio");
    }
    size_t melhorIndice = 0;
    for (size_t i = 1; i < valores.size(); ++i) {
        if (valores[i] > valores[melhorIndice]) {
            melhorIndice = i;
        }
    }
    return melhorIndice;
}

} // namespace Utils
