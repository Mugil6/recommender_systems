This repository contains the Jupyter Notebook submission for the Recommender Systems: Content-Based and Collaborative Filtering assignment. The notebook implements a comprehensive suite of recommendation algorithms, ranging from foundational similarity metrics to advanced Deep Learning and Reinforcement Learning models.

Implemented Tasks:

    Part 1: Content-Based Filtering (TF-IDF & User-Profiles).

    Part 2: Collaborative Filtering (User-Based & Item-Based via Pearson/Cosine Similarity).

    Part 3: Matrix Factorization (Custom scipy SVD & scikit-surprise implementation).

    Part 4: Hybrid Recommendation Model (Random Forest Meta-Learner blending CF and CBF scores).

    Part 5: Learning-Based Systems (Two-Tower PyTorch Neural Network & Q-Learning RL Agent).

    Part 6: Explainability (SHAP Feature Analysis, k-NN Neighborhood Justification, & LIME Perturbation).

Dataset Setup

This notebook is optimized for the MovieLens Small Dataset (100,000 ratings) to ensure memory-efficient execution during matrix operations and model training.

    Download the dataset: ml-latest-small.zip.

    Extract the archive and place movies.csv and ratings.csv directly into the same directory as the .ipynb notebook.

Environment & Dependencies

To execute this notebook successfully without dependency conflicts, please ensure you are running Python 3.11+ and install the following packages.

Critical Note on NumPy: The scikit-surprise and shap libraries require NumPy 1.x. Using NumPy 2.0+ will cause compilation crashes.

Run the following command in your terminal or command prompt to set up the environment:
pip install pandas "numpy<2" scikit-learn scipy scikit-surprise torch shap lime matplotlib

(Windows Users: If scikit-surprise fails to install, you must install the "Desktop development with C++" workload via the Microsoft Visual Studio Build Tools).

Execution Instructions

    Open the Jupyter Notebook (.ipynb file).

    Ensure your kernel is connected to the environment where the above dependencies were installed.

    Click Kernel -> Restart & Run All to execute the notebook from top to bottom.

    The notebook is designed to run sequentially. Data structures (like the tfidf_matrix and user_movie_matrix) generated in earlier cells are required for the Hybrid and Explainability tasks in later cells.

Known Workarounds Implemented

    Deep Learning Framework: The Neural Network (Task 8) was implemented using PyTorch instead of TensorFlow/Keras to ensure cross-platform stability and avoid tensorflow.compat compilation issues on Windows environments.

    LIME Visualization: The interactive show_in_notebook() HTML widget for LIME (Task 12) relies on deprecated IPython paths and may throw an ImportError. This has been patched to output a standard Matplotlib pyplot figure, ensuring the explainability chart renders reliably for grading