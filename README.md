# Titanic — Flujo reproducible de clasificación y prevención de *data leakage*

Proyecto práctico de aprendizaje automático tabular sobre el dataset clásico del Titanic, enfocado en construir *pipelines* limpios en `scikit-learn`, evitar fugas de datos (*data leakage*) durante la imputación y transformación, y comparar iterativamente ingeniería de variables, regularización y ensambles bajo validación cruzada estratificada (`StratifiedKFold`).

## Estructura del repositorio

- `data/raw/`: Datos originales de Kaggle (`train.csv`, `test.csv` — excluidos de Git).
- `notebooks/NTB_1.ipynb`: Baseline reproducible, `ColumnTransformer` y validación de entrega.
- `notebooks/NTB_2.ipynb`: Iteración `v2`: interacciones de dominio, `GroupAgeImputer` y `SoftVoting`.
- `notebooks/NTB_3.ipynb`: Iteración `v3`: agrupación por boleto, `cabin_deck` y regularización.
- `reports/`: Archivos de envío validados (`submission_v2_lr.csv`, `submission_v3.csv`).
- `.gitignore`
- `README.md`

## Evolución de los notebooks

| Notebook | Enfoque principal | Ingeniería de variables clave | Modelos evaluados |
| :--- | :--- | :--- | :--- |
| **`NTB_1.ipynb`** | Línea base sin fuga de datos y control de calidad del archivo de salida | `family_size`, `title`, `fare_per_person` | Modelos base basados en árboles (`HistGradientBoosting`, `RandomForest`) |
| **`NTB_2.ipynb`** | Interacciones de género/clase, imputación jerárquica de edad y ensamble | `age_was_missing`, `has_cabin`, `sex_pclass`, `sex_is_alone`, `sex_title` + `GroupAgeImputer` ajustado por *fold* | `HistGradientBoosting`, `GradientBoosting`, `RandomForest`, `ExtraTrees`, `LogisticRegression`, `SVC_RBF`, `SoftVoting_RF_LR_SVC` |
| **`NTB_3.ipynb`** | Señales de grupo por boleto, cubierta de cabina y control de sobreajuste | `ticket_group_size`, `fare_per_person` por boleto, `cabin_deck` (`U` para nulos) | `LogisticRegression` (`C=0.5`, `C=0.2`), `GradientBoosting` y `HistGradientBoosting` regularizados |

## Prácticas técnicas aplicadas

* **Cero *data leakage*:** Todas las imputaciones (`SimpleImputer` y el transformador personalizado `GroupAgeImputer`), codificaciones (`OneHotEncoder(handle_unknown="ignore")`) y escalados (`StandardScaler`) están encapsulados dentro de `Pipeline` y `ColumnTransformer`, ajustándose exclusivamente sobre cada partición de entrenamiento en `StratifiedKFold(n_splits=5)`.
* **Evaluación consistente:** Comparación simultánea de *accuracy*, *ROC-AUC*, desviación estándar entre *folds* y brecha *train–validación* (`gap_train_val`) para priorizar generalización frente a sobreajuste.
* **Validación automatizada de entregas:** Aserciones explícitas antes de exportar cada CSV en `reports/` (existencia de archivo, 418 filas esperadas, esquema `PassengerId,Survived` y cero valores nulos).

## Requisitos y ejecución

1. **Entorno recomendado:** Python 3.10+ con `numpy`, `pandas` y `scikit-learn` (por ejemplo, mediante Conda/Jupyter).
2. **Datos:** Colocar `train.csv` y `test.csv` dentro de `data/raw/`.
3. **Ejecución:** Abrir los cuadernos en `notebooks/` en orden (`NTB_1.ipynb` → `NTB_2.ipynb` → `NTB_3.ipynb`) y ejecutar todas las celdas.
