# Copyright (c) 2026 Guilherme de Medeiros Ellena
# IMECC - UNICAMP
# MIT License — see LICENSE for details.
#
# ==============================================================================
# Strings em Português (Brasil)
# ==============================================================================

STRINGS = {
    # ─── Geral ────────────────────────────────────────────────────────────
    "app_title": "Simulador de Rede Neural",
    "language": "Idioma",

    # ─── Seções do Painel ────────────────────────────────────────────────
    "section_architecture": "Arquitetura",
    "section_training": "Treinamento",
    "section_dataset": "Conjunto de Dados",
    "section_controls": "Controles",
    "section_info": "Informações",
    "section_mode": "Modo do Motor",
    "section_visualization": "Visualização",

    # ─── Arquitetura ─────────────────────────────────────────────────────
    "layers": "Camadas",
    "neurons": "Neurônios",
    "add_layer": "+ Adicionar Camada",
    "remove_layer": "Remover",
    "layer_n": "Camada {n}",
    "input_layer": "Entrada",
    "output_layer": "Saída",
    "hidden_layer": "Oculta {n}",
    "activation": "Ativação",

    # ─── Ativações ───────────────────────────────────────────────────────
    "act_relu": "ReLU",
    "act_leaky_relu": "Leaky ReLU",
    "act_sigmoid": "Sigmoid",
    "act_tanh": "Tanh",
    "act_softmax": "Softmax",
    "act_linear": "Linear",
    "act_none": "Nenhuma",

    # ─── Treinamento ─────────────────────────────────────────────────────
    "learning_rate": "Taxa de Aprendizado",
    "optimizer": "Otimizador",
    "loss_function": "Função de Perda",
    "batch_size": "Tamanho do Lote",
    "epochs": "Épocas",
    "opt_sgd": "SGD",
    "opt_sgd_momentum": "SGD + Momento",
    "opt_adam": "Adam",
    "loss_mse": "MSE (Erro Quadrático)",
    "loss_cross_entropy": "Entropia Cruzada",

    # ─── Conjuntos de Dados ──────────────────────────────────────────────
    "dataset_xor": "XOR",
    "dataset_circles": "Círculos",
    "dataset_moons": "Meias-luas",
    "dataset_spiral": "Espiral",
    "dataset_gaussian": "Gaussianas",
    "dataset_mnist": "MNIST (Dígitos)",
    "loading_mnist": "Baixando MNIST...",
    "samples": "Amostras",

    # ─── Controles ───────────────────────────────────────────────────────
    "train": "Treinar",
    "stop": "Parar",
    "step": "Passo",
    "reset": "Reiniciar",
    "reset_weights": "Reiniciar Pesos",
    "pause": "Pausar",
    "resume": "Continuar",
    "predict": "Prever",
    "speed": "Velocidade",
    "auto_train": "Treinar Automático",

    # ─── Informações ─────────────────────────────────────────────────────
    "epoch": "Época",
    "loss": "Perda",
    "accuracy": "Acurácia",
    "total_params": "Parâmetros",
    "training_time": "Tempo",
    "status_idle": "Ocioso",
    "status_training": "Treinando...",
    "status_done": "Concluído",
    "status_paused": "Pausado",

    # ─── Modo ────────────────────────────────────────────────────────────
    "mode_numpy": "NumPy (Do Zero)",
    "mode_pytorch": "PyTorch",
    "compare_results": "Comparar Resultados",
    "validation_match": "✓ Resultados iguais!",
    "validation_mismatch": "✗ Resultados diferentes!",

    # ─── Visualização ────────────────────────────────────────────────────
    "show_weights": "Mostrar Pesos",
    "show_gradients": "Mostrar Gradientes",
    "show_activations": "Mostrar Ativações",
    "animate_forward": "Animar Forward",
    "animate_backward": "Animar Backward",
    "decision_boundary": "Fronteira de Decisão",
    "step_by_step": "Modo Passo a Passo",

    # ─── Tooltips ────────────────────────────────────────────────────────
    "tooltip_neuron": "Neurônio {layer},{index}",
    "tooltip_pre_activation": "z = Σ(wᵢxᵢ) + b",
    "tooltip_post_activation": "a = {fn}(z)",
    "tooltip_weight": "w = {value:.4f}",
    "tooltip_gradient": "∂L/∂w = {value:.6f}",
    "tooltip_bias": "b = {value:.4f}",

    # ─── Modais ──────────────────────────────────────────────────────────
    "modal_compare_title": "Comparação NumPy vs PyTorch",
    "modal_input_title": "Entrada Personalizada",
    "modal_help_title": "Atalhos de Teclado",
    "close": "Fechar",

    # ─── Ajuda ───────────────────────────────────────────────────────────
    "help_space": "Espaço — Treinar / Pausar",
    "help_s": "S — Um Passo",
    "help_r": "R — Reiniciar Pesos",
    "help_l": "L — Alternar Idioma",
    "help_m": "M — Alternar NumPy/PyTorch",
    "help_h": "H — Mostrar Ajuda",
    "help_esc": "Esc — Fechar Modal",
    "help_scroll": "Scroll — Zoom na Rede",
}
