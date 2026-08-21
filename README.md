# GreyCNN

**GreyCNN** é uma Rede Neural Convolucional (CNN) desenvolvida em **C++**, criada com o objetivo de estudar, implementar e evoluir sistemas de **visão computacional e aprendizado profundo** com baixo nível de abstração e maior controle sobre a arquitetura e o processamento.

O projeto faz parte de uma iniciativa experimental voltada ao desenvolvimento de modelos próprios de Inteligência Artificial, com foco inicial em **classificação de imagens**.

> **Status:** Em desenvolvimento 🚧

## 🎯 Objetivo

O objetivo da GreyCNN é construir uma CNN de forma progressiva, permitindo compreender e implementar diretamente em C++ os principais componentes envolvidos em uma rede neural convolucional.

A primeira versão do projeto utiliza um problema simples de classificação com duas categorias:

* 🐱 **Cat**
* 🐶 **Dog**

Essa primeira etapa serve como base para validar a arquitetura, o treinamento, a inferência e o processamento de imagens antes da expansão para problemas mais complexos.

## 🧠 Arquitetura

A GreyCNN está sendo desenvolvida com foco em implementação própria dos principais elementos de uma CNN, incluindo:

* Convolução;
* Filtros e kernels;
* Feature maps;
* Funções de ativação;
* Pooling;
* Camadas densas;
* Propagação direta (*Forward Propagation*);
* Retropropagação (*Backpropagation*);
* Função de perda;
* Otimização dos pesos;
* Treinamento;
* Inferência;
* Classificação de imagens.

A intenção é evitar depender excessivamente de frameworks de alto nível, permitindo estudar o funcionamento interno de uma rede neural e controlar diretamente sua implementação.

## ⚙️ Tecnologias

* **C++**
* Álgebra linear
* Probabilidade e estatística
* Machine Learning
* Deep Learning
* Processamento digital de imagens

## 📊 Dataset inicial

A primeira versão utiliza um conjunto de imagens contendo duas classes:

```text
Dataset
├── Cat
└── Dog
```

O modelo aprende a identificar padrões visuais presentes nas imagens e utiliza esses padrões para determinar a classe de uma nova imagem.

## 🚀 Roadmap

O desenvolvimento da GreyCNN será realizado de forma incremental.

### Fase 1 — CNN básica

* [x] Estrutura inicial do projeto
* [ ] Carregamento de imagens
* [ ] Pré-processamento
* [ ] Implementação da convolução
* [ ] Funções de ativação
* [ ] Pooling
* [ ] Camadas densas
* [ ] Forward propagation
* [ ] Backpropagation
* [ ] Treinamento
* [ ] Classificação Cat/Dog

### Fase 2 — Evolução do modelo

* [ ] Otimizadores
* [ ] Regularização
* [ ] Data augmentation
* [ ] Avaliação de métricas
* [ ] Matriz de confusão
* [ ] Salvamento e carregamento de modelos
* [ ] Melhoria de desempenho

### Fase 3 — Visão computacional avançada

* [ ] Aumento do número de classes
* [ ] Detecção de objetos
* [ ] Segmentação de imagens
* [ ] Processamento em tempo real
* [ ] Otimização para inferência

### Fase 4 — Sistemas especializados

A longo prazo, a GreyCNN poderá servir como base experimental para sistemas de **visão computacional especializados**, incluindo aplicações de apoio à análise de ambientes e situações complexas.

O foco desta etapa será o desenvolvimento de tecnologia de **percepção e análise**, e não a tomada autônoma de decisões.

## 🏗️ Filosofia do projeto

A GreyCNN não tem como objetivo apenas utilizar uma CNN pronta.

A proposta é **entender e construir a tecnologia por baixo dos frameworks**, estudando matematicamente como os dados são transformados desde a entrada da imagem até a saída da rede.

> **Do pixel à decisão, uma operação matemática por vez.**

## 📌 Estado atual

O projeto encontra-se em desenvolvimento.

A classificação **Cat vs Dog** representa apenas o primeiro experimento da GreyCNN. A arquitetura será gradualmente expandida conforme novos conceitos de Matemática, Estatística, Machine Learning e Deep Learning forem incorporados ao projeto.

---

**GreyCNN — Building Intelligence from Mathematics.**

