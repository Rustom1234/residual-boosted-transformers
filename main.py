import os
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

max_len = 256
vocab_size = 30000

rounds = 5
learning_rate = 0.5
batch_size = 256
epochs_weak = 3
epochs_strong = 10

embed_dim_weak = 64
ff_dim_weak = 128
num_heads_weak = 4
num_layers_weak = 1
dropout_rate_weak = 0.1

embed_dim_strong = 128
ff_dim_strong = 256
num_heads_strong = 4
num_layers_strong = 2
dropout_rate_strong = 0.2

strong_model_path = "strong_transformer_best_{dataset}.keras"


def plot_confusion_matrix(cm, class_names, title, cmap="Blues", save_path=None):
    """Plot and save normalized confusion matrix."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, cmap=cmap, values_format=".2f", colorbar=True)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    
    if save_path is not None:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
        print(f"Saved confusion matrix to: {save_path}")
    
    plt.close(fig)


def build_transformer_block(x, embed_dim, num_heads, ff_dim, dropout, block_name):
    attn = tf.keras.layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim,
        name=f"{block_name}_mha"
    )(x, x)
    attn = tf.keras.layers.Dropout(dropout)(attn)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(
        tf.keras.layers.Add()([x, attn])
    )

    ff = tf.keras.layers.Dense(ff_dim, activation="relu")(x)
    ff = tf.keras.layers.Dense(embed_dim)(ff)
    ff = tf.keras.layers.Dropout(dropout)(ff)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(
        tf.keras.layers.Add()([x, ff])
    )
    return x


def build_positional_encoding_layer(seq_len, embed_dim, prefix):
    positions = tf.range(start=0, limit=seq_len, delta=1)
    return tf.keras.layers.Embedding(
        input_dim=seq_len,
        output_dim=embed_dim,
        name=f"{prefix}pos_embedding"
    )(positions)


def build_weak_transformer(input_len, vocab_size, num_classes):
    inputs = tf.keras.Input(shape=(input_len,), dtype="int32", name="tokens")
    x = tf.keras.layers.Embedding(vocab_size, embed_dim_weak, name="weak_token_embedding")(inputs)
    x += build_positional_encoding_layer(input_len, embed_dim_weak, "weak_")

    for i in range(num_layers_weak):
        x = build_transformer_block(
            x,
            embed_dim=embed_dim_weak,
            num_heads=num_heads_weak,
            ff_dim=ff_dim_weak,
            dropout=dropout_rate_weak,
            block_name=f"weak_block_{i+1}"
        )

    x = tf.keras.layers.GlobalAveragePooling1D(name="weak_gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate_weak, name="weak_head_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="linear", name="weak_residual_output")(x)

    model = tf.keras.Model(inputs, outputs, name="weak_transformer_regressor")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="mse",
        metrics=["mse"]
    )
    return model


def build_stronger_transformer(input_len, vocab_size, num_classes):
    inputs = tf.keras.Input(shape=(input_len,), dtype="int32", name="tokens")
    x = tf.keras.layers.Embedding(vocab_size, embed_dim_strong, name="strong_token_embedding")(inputs)
    x += build_positional_encoding_layer(input_len, embed_dim_strong, "strong_")

    for i in range(num_layers_strong):
        x = build_transformer_block(
            x,
            embed_dim=embed_dim_strong,
            num_heads=num_heads_strong,
            ff_dim=ff_dim_strong,
            dropout=dropout_rate_strong,
            block_name=f"strong_block_{i+1}"
        )

    x = tf.keras.layers.GlobalAveragePooling1D(name="strong_gap")(x)
    x = tf.keras.layers.Dropout(dropout_rate_strong, name="strong_head_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="strong_class_output")(x)

    model = tf.keras.Model(inputs, outputs, name="strong_transformer_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_strong_uncompiled(embed_dim, num_heads, ff_dim, num_layers, num_classes):
    inputs = tf.keras.Input(shape=(max_len,), dtype="int32")
    x = tf.keras.layers.Embedding(vocab_size, embed_dim)(inputs)
    x += build_positional_encoding_layer(max_len, embed_dim, "tmp_")

    for i in range(num_layers):
        x = build_transformer_block(
            x, embed_dim, num_heads, ff_dim, dropout_rate_strong, f"tmp_block_{i}"
        )

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def auto_size_strong_model(num_classes):
    weak_params = build_weak_transformer(max_len, vocab_size, num_classes).count_params()
    target = rounds * weak_params

    embed_candidates = [64, 96, 128, 160, 192, 256, 320]
    ff_mults = [2, 4, 6, 8]
    head_candidates = [2, 4, 6, 8, 12]
    layer_candidates = [1, 2, 3, 4, 5, 6]

    best = None

    for e in embed_candidates:
        for h in head_candidates:
            for m in ff_mults:
                ff = e * m
                for l in layer_candidates:
                    model = build_strong_uncompiled(e, h, ff, l, num_classes)
                    p = model.count_params()
                    diff = abs(p - target)
                    if best is None or diff < best[0]:
                        best = (diff, p, e, h, ff, l)

    diff, p, e, h, ff, l = best
    return weak_params, target, p, e, h, ff, l


def print_param_report(num_classes, dataset_name):
    weak_model = build_weak_transformer(max_len, vocab_size, num_classes)
    strong_model = build_stronger_transformer(max_len, vocab_size, num_classes)

    weak_params = weak_model.count_params()
    strong_params = strong_model.count_params()
    target = rounds * weak_params

    ratio = strong_params / target if target > 0 else float("nan")
    rel_diff = abs(strong_params - target) / target if target > 0 else float("nan")

    print("\n")
    print(f"[{dataset_name}] PARAMETER COUNT REPORT")
    print(f"[{dataset_name}] Weak model params : {weak_params:,}")
    print(f"[{dataset_name}] Target params (rounds*weak) : {target:,}")
    print(f"[{dataset_name}] Strong model params (auto-sized) : {strong_params:,}")
    print(f"[{dataset_name}] Strong / Target ratio : {ratio:.4f}")
    print(f"[{dataset_name}] Relative difference : {rel_diff:.2%}")
    print("\n")


def vectorize_texts(X_train_text, X_val_text, X_test_text, dataset_name):
    print(f"\n[{dataset_name}] Adapting TextVectorization on training texts")
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=max_len
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(X_train_text).batch(1024))
    print(f"[{dataset_name}] Vectorization adapt complete.")

    X_train = vectorizer(tf.constant(X_train_text)).numpy()
    X_val = vectorizer(tf.constant(X_val_text)).numpy()
    X_test = vectorizer(tf.constant(X_test_text)).numpy()

    print(f"[{dataset_name}] X_train shape: {X_train.shape}")
    print(f"[{dataset_name}] X_val shape: {X_val.shape}")
    print(f"[{dataset_name}] X_test shape: {X_test.shape}")

    return X_train, X_val, X_test


def softmax_np(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_accuracy_from_logits(logits, y_true):
    probs = softmax_np(logits)
    preds = np.argmax(probs, axis=-1)
    return np.mean(preds == y_true)


def probs_from_logits(logits):
    return softmax_np(logits)


def preds_and_conf_from_probs(probs):
    preds = np.argmax(probs, axis=-1)
    conf = np.max(probs, axis=-1)
    return preds, conf


def expected_calibration_error(probs, y_true, n_bins=10):
    conf = np.max(probs, axis=-1)
    pred = np.argmax(probs, axis=-1)
    correct = (pred == y_true).astype(np.float32)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if mask.any():
            bin_acc = correct[mask].mean()
            bin_conf = conf[mask].mean()
            ece += (mask.mean()) * abs(bin_acc - bin_conf)
    return float(ece)


def print_sklearn_error_analysis(dataset_name, model_name, y_true, probs, class_names, 
                                 split_name="VAL", texts=None, top_k=8):
    y_pred, conf = preds_and_conf_from_probs(probs)

    print("\n")
    print(f"[{dataset_name}] ERROR ANALYSIS: {model_name}")
    print("\n")

    cm = confusion_matrix(y_true, y_pred)
    print(f"[{dataset_name}] Confusion matrix (rows=true, cols=pred):\n{cm}")

    # Save confusion matrix visualization
    safe_model_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    cm_save_path = f"{dataset_name}_{safe_model_name}_{split_name.lower()}_cm_norm.png"
    plot_confusion_matrix(
        cm, 
        class_names=class_names,
        title=f"{dataset_name.upper()} - {model_name} ({split_name})",
        save_path=cm_save_path
    )

    print(f"\n[{dataset_name}] Classification report:")
    print(classification_report(y_true, y_pred, digits=4))

    correct = (y_pred == y_true)
    print(f"[{dataset_name}] Confidence (overall): mean={conf.mean():.4f}, median={np.median(conf):.4f}")
    if correct.any():
        print(f"[{dataset_name}] Confidence (correct): mean={conf[correct].mean():.4f}")
    if (~correct).any():
        print(f"[{dataset_name}] Confidence (wrong):   mean={conf[~correct].mean():.4f}")

    if texts is not None:
        wrong_idx = np.where(~correct)[0]
        if wrong_idx.size > 0:
            wrong_sorted = wrong_idx[np.argsort(-conf[wrong_idx])]
            print(f"\n[{dataset_name}] Top-{min(top_k, wrong_sorted.size)} high-confidence WRONG examples:")
            for i in wrong_sorted[:top_k]:
                snippet = str(texts[i])
                if len(snippet) > 220:
                    snippet = snippet[:220] + "..."
                print(f"  idx={i} true={int(y_true[i])} pred={int(y_pred[i])} conf={conf[i]:.3f} | {snippet}")
        else:
            print(f"\n[{dataset_name}] No wrong examples.")

    print("\n")
    return {"cm": cm}


def residual_boosting_transformers(X_train, y_train,
                                   X_val, y_val,
                                   X_test, y_test,
                                   num_classes,
                                   dataset_name):
    print(f"\n[{dataset_name}] Residual Boosting with Weak Transformers")
    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    n_test = X_test.shape[0]

    y_train_oh = tf.one_hot(y_train, depth=num_classes).numpy()
    y_val_oh = tf.one_hot(y_val, depth=num_classes).numpy()

    ensemble_logits_train = np.zeros((n_train, num_classes), dtype=np.float32)
    ensemble_logits_val = np.zeros((n_val, num_classes), dtype=np.float32)
    ensemble_logits_test = np.zeros((n_test, num_classes), dtype=np.float32)

    best_val_acc = 0.0
    best_round = 0

    for r in range(1, rounds + 1):
        print(f"[{dataset_name}] Boosting round {r}/{rounds}")

        probs_train = softmax_np(ensemble_logits_train)
        probs_val = softmax_np(ensemble_logits_val)

        residual_train = y_train_oh - probs_train
        residual_val = y_val_oh - probs_val

        print(
            f"[{dataset_name}] Residual stats (train): "
            f"min={residual_train.min():.4f}, max={residual_train.max():.4f}, "
            f"mean={residual_train.mean():.4f}"
        )

        weak_model = build_weak_transformer(max_len, vocab_size, num_classes)

        weak_model.fit(
            X_train,
            residual_train,
            validation_data=(X_val, residual_val),
            batch_size=batch_size,
            epochs=epochs_weak,
            verbose=2
        )

        weak_train_logits = weak_model.predict(X_train, batch_size=batch_size, verbose=0)
        weak_val_logits = weak_model.predict(X_val, batch_size=batch_size, verbose=0)
        weak_test_logits = weak_model.predict(X_test, batch_size=batch_size, verbose=0)

        ensemble_logits_train += learning_rate * weak_train_logits
        ensemble_logits_val += learning_rate * weak_val_logits
        ensemble_logits_test += learning_rate * weak_test_logits

        val_acc = compute_accuracy_from_logits(ensemble_logits_val, y_val)
        test_acc = compute_accuracy_from_logits(ensemble_logits_test, y_test)
        print(f"[{dataset_name}] After model {r}, ensemble val accuracy:  {val_acc:.4f}")
        print(f"[{dataset_name}] After model {r}, ensemble test accuracy: {test_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_round = r

    final_val_acc = compute_accuracy_from_logits(ensemble_logits_val, y_val)
    final_test_acc = compute_accuracy_from_logits(ensemble_logits_test, y_test)

    print(f"\n[{dataset_name}] Final Residual Boosting Ensemble Evaluation")
    print(f"[{dataset_name}] Best round (by val acc): {best_round} with val acc {best_val_acc:.4f}")
    print(f"[{dataset_name}] Final ensemble val accuracy:  {final_val_acc:.4f}")
    print(f"[{dataset_name}] Final ensemble test accuracy: {final_test_acc:.4f}")

    val_probs = probs_from_logits(ensemble_logits_val)
    test_probs = probs_from_logits(ensemble_logits_test)

    return final_val_acc, final_test_acc, best_round, best_val_acc, val_probs, test_probs


def train_stronger_baseline(X_train, y_train,
                            X_val, y_val,
                            X_test, y_test,
                            num_classes,
                            dataset_name):
    print(f"\n[{dataset_name}] Training Single Stronger Transformer Baseline")
    strong_model = build_stronger_transformer(max_len, vocab_size, num_classes)

    model_path = strong_model_path.format(dataset=dataset_name)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            mode="max",
            verbose=1
        )
    ]

    strong_model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs_strong,
        callbacks=callbacks,
        verbose=2
    )

    val_loss, val_acc = strong_model.evaluate(X_val, y_val, batch_size=batch_size, verbose=0)
    test_loss, test_acc = strong_model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)

    print(f"\n[{dataset_name}] Stronger Transformer Evaluation")
    print(f"[{dataset_name}] Strong model val accuracy:  {val_acc:.4f}")
    print(f"[{dataset_name}] Strong model test accuracy: {test_acc:.4f}")

    if os.path.exists(model_path):
        print(f"\n[{dataset_name}] Reloading best strong model from {model_path} for verification...")
        best_model = tf.keras.models.load_model(model_path)
        _, val_acc_ckpt = best_model.evaluate(X_val, y_val, batch_size=batch_size, verbose=0)
        _, test_acc_ckpt = best_model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
        print(f"[{dataset_name}] Stronger Transformer Evaluation (reloaded checkpoint)")
        print(f"[{dataset_name}] Reloaded strong model val accuracy:  {val_acc_ckpt:.4f}")
        print(f"[{dataset_name}] Reloaded strong model test accuracy: {test_acc_ckpt:.4f}")
        val_acc, test_acc = val_acc_ckpt, test_acc_ckpt

    val_probs = strong_model.predict(X_val, batch_size=batch_size, verbose=0)
    test_probs = strong_model.predict(X_test, batch_size=batch_size, verbose=0)

    return val_acc, test_acc, val_probs, test_probs


def load_yelp_polarity(max_train=150000, max_test=30000):
    print("\nLoading Yelp Polarity Reviews from tfds")

    train_split = f"train[:{max_train}]" if max_train is not None else "train"
    test_split = f"test[:{max_test}]" if max_test is not None else "test"

    (train_ds, test_ds), info = tfds.load(
        "yelp_polarity_reviews",
        split=[train_split, test_split],
        as_supervised=True,
        with_info=True,
    )

    num_classes = info.features["label"].num_classes

    train_texts, train_labels = [], []
    for text, label in tfds.as_numpy(train_ds):
        train_texts.append(text.decode("utf-8"))
        train_labels.append(int(label))

    test_texts, test_labels = [], []
    for text, label in tfds.as_numpy(test_ds):
        test_texts.append(text.decode("utf-8"))
        test_labels.append(int(label))

    train_texts = np.array(train_texts, dtype=object)
    train_labels = np.array(train_labels, dtype=np.int32)
    test_texts = np.array(test_texts, dtype=object)
    test_labels = np.array(test_labels, dtype=np.int32)

    num_train = int(0.8 * len(train_texts))
    X_train_text = train_texts[:num_train]
    y_train = train_labels[:num_train]
    X_val_text = train_texts[num_train:]
    y_val = train_labels[num_train:]

    print(f"Yelp Polarity - Train: {len(X_train_text)}, Val: {len(X_val_text)}, Test: {len(test_texts)}")
    print(f"Yelp Polarity - Number of classes: {num_classes}")

    return X_train_text, y_train, X_val_text, y_val, test_texts, test_labels, num_classes


def load_mnli(max_train=200000):
    print("\nLoading GLUE MNLI from tfds")

    train_ds, val_match_ds, val_mismatch_ds = tfds.load(
        "glue/mnli",
        split=["train", "validation_matched", "validation_mismatched"],
        as_supervised=False,
        with_info=False,
    )

    def _extract(ds, max_examples=None):
        texts, labels = [], []
        for i, ex in enumerate(tfds.as_numpy(ds)):
            if max_examples is not None and i >= max_examples:
                break
            premise = ex["premise"].decode("utf-8")
            hypothesis = ex["hypothesis"].decode("utf-8")
            label = int(ex["label"])
            if label < 0:
                continue
            texts.append(premise + " [SEP] " + hypothesis)
            labels.append(label)
        return np.array(texts, dtype=object), np.array(labels, dtype=np.int32)

    X_train_text, y_train = _extract(train_ds, max_examples=max_train)
    X_val_text, y_val = _extract(val_match_ds, max_examples=None)
    X_test_text, y_test = _extract(val_mismatch_ds, max_examples=None)

    num_classes = 3
    print(f"MNLI - Train: {len(X_train_text)}, Val (matched): {len(X_val_text)}, Test (mismatched): {len(X_test_text)}")
    print(f"MNLI - Number of classes: {num_classes}")

    return X_train_text, y_train, X_val_text, y_val, X_test_text, y_test, num_classes


def run_experiment(dataset_name,
                   X_train_text, y_train,
                   X_val_text, y_val,
                   X_test_text, y_test,
                   num_classes,
                   class_names):
    global embed_dim_strong, num_heads_strong, ff_dim_strong, num_layers_strong

    X_train, X_val, X_test = vectorize_texts(X_train_text, X_val_text, X_test_text, dataset_name)

    weak_params, target, selected, e, h, ff, l = auto_size_strong_model(num_classes)
    embed_dim_strong = e
    num_heads_strong = h
    ff_dim_strong = ff
    num_layers_strong = l

    print_param_report(num_classes, dataset_name)

    boost_val, boost_test, best_round, best_round_val, boost_val_probs, boost_test_probs = residual_boosting_transformers(
        X_train, y_train, X_val, y_val, X_test, y_test, num_classes, dataset_name
    )

    strong_val, strong_test, strong_val_probs, strong_test_probs = train_stronger_baseline(
        X_train, y_train, X_val, y_val, X_test, y_test, num_classes, dataset_name
    )

    print_sklearn_error_analysis(dataset_name, "Boosted Weak Ensemble", y_val, boost_val_probs, 
                                 class_names, split_name="VAL", texts=X_val_text, top_k=8)
    print_sklearn_error_analysis(dataset_name, "Strong Transformer", y_val, strong_val_probs, 
                                 class_names, split_name="VAL", texts=X_val_text, top_k=8)

    print_sklearn_error_analysis(dataset_name, "Boosted Weak Ensemble", y_test, boost_test_probs, 
                                 class_names, split_name="TEST", texts=X_test_text, top_k=8)
    print_sklearn_error_analysis(dataset_name, "Strong Transformer", y_test, strong_test_probs, 
                                 class_names, split_name="TEST", texts=X_test_text, top_k=8)

    return {
        "dataset": dataset_name,
        "weak_params": weak_params,
        "target_params": target,
        "strong_params": selected,
        "strong_embed_dim": e,
        "strong_heads": h,
        "strong_ff_dim": ff,
        "strong_layers": l,
        "boost_val": boost_val,
        "boost_test": boost_test,
        "boost_best_round": best_round,
        "boost_best_round_val": best_round_val,
        "strong_val": strong_val,
        "strong_test": strong_test,
    }


def main():
    tf.random.set_seed(42)
    np.random.seed(42)

    print("\nExperiment 1: Yelp Polarity\n")
    X_train_text, y_train, X_val_text, y_val, X_test_text, y_test, num_classes = load_yelp_polarity()
    res_yelp = run_experiment(
        "yelp",
        X_train_text, y_train,
        X_val_text, y_val,
        X_test_text, y_test,
        num_classes,
        class_names=["Negative", "Positive"]
    )

    print("\nExperiment 2: GLUE MNLI\n")
    X_train_text, y_train, X_val_text, y_val, X_test_text, y_test, num_classes = load_mnli()
    res_mnli = run_experiment(
        "mnli",
        X_train_text, y_train,
        X_val_text, y_val,
        X_test_text, y_test,
        num_classes,
        class_names=["Entailment", "Neutral", "Contradiction"]
    )

    print("\nSummary: Boosted Weak Transformers vs Strong Transformer\n")
    for res in [res_yelp, res_mnli]:
        print(f"\nDataset: {res['dataset']}")
        print(f"  Weak params : {res['weak_params']:,}")
        print(f"  Target params (rounds*weak): {res['target_params']:,}")
        print(f"  Strong params (auto-sized) : {res['strong_params']:,}")
        print(
            "  Strong config              : "
            f"embed={res['strong_embed_dim']}, heads={res['strong_heads']}, "
            f"ff={res['strong_ff_dim']}, layers={res['strong_layers']}"
        )
        print(f"  Boosted weak Transformers - val: {res['boost_val']:.4f}, test: {res['boost_test']:.4f}")
        print(f"    (best round = {res['boost_best_round']} with val acc {res['boost_best_round_val']:.4f})")
        print(f"  Strong Transformer        - val: {res['strong_val']:.4f}, test: {res['strong_test']:.4f}")


if __name__ == "__main__":
    main()