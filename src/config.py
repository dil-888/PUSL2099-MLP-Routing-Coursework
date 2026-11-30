CONFIG = {
    
    "num_cities": 100,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "normalization_method": "max",
    "reference_method": "nearest_neighbor_2opt",

    "input_size": 400,
    "hidden_sizes": (128, 64),
    "output_size": 100,
    "activation": "relu",
    "loss_function": "cross_entropy",
    "use_visited_mask": True,
    "dropout_rate": 0.0,

    "epochs": 100,
    "batch_size": 32,
    "random_seed": 42,
    "shuffle_train": True,
    "shuffle_val": False,
    "shuffle_test": False,
    "drop_last": False,
    "early_stopping": False,
    "num_workers": 0,
    "device": "cpu",

    "optimizers": (
        "sgd",
        "sgd_momentum",
        "adam",
        "rmsprop",
        "adagrad"
    ),

    "optimizer_params": {
        "sgd": {
            "lr": 0.01,
            "momentum": 0.0,
            "dampening": 0.0,
            "nesterov": False,
            "weight_decay": 0.0
        },
        "sgd_momentum": {
            "lr": 0.01,
            "momentum": 0.9,
            "dampening": 0.0,
            "nesterov": False,
            "weight_decay": 0.0
        },
        "adam": {
            "lr": 0.001,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0
        },
        "rmsprop": {
            "lr": 0.001,
            "alpha": 0.99,
            "eps": 1e-8,
            "momentum": 0.0,
            "centered": False,
            "weight_decay": 0.0
        },
        "adagrad": {
            "lr": 0.01,
            "eps": 1e-10,
            "lr_decay": 0.0,
            "initial_accumulator_value": 0.0,
            "weight_decay": 0.0
        }
    },

   
    "learning_rate_candidates": (
        0.0001,
        0.001,
        0.01
    ),
 
    "data_path": "data/tsp_data_100_distance_matrix.csv",
    "results_dir": "results",
    "figures_dir": "results/figures",
    "report_dir": "report",
    "docs_dir": "docs",
    "tests_dir": "tests",

    "timing_unit": "seconds",
    "include_validation_time": False
}
