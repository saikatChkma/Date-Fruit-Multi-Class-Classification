# Date Fruit Classification using ANN

A multi-class classification project that uses an **Artificial Neural
Network (ANN)** built with **PyTorch** to classify date fruits into
seven categories based on their physical, shape, and
color/texture-related features.

## Project Overview

The dataset contains **898 samples**, **34 input features**, and one
target column (`Class`). The ANN learns patterns from the 34 numerical
features and predicts the date-fruit class.

### Date-fruit classes

-   BERHI
-   DEGLET
-   DOKOL
-   IRAQI
-   ROTANA
-   SAFAVI
-   SOGAY

## Dataset

**File:** `DateFruit_Dataset.csv`

-   Total records: 898
-   Input features: 34
-   Target column: `Class`
-   Missing values: None found in the notebook's null-value check
-   Number of classes: 7

The 34 features include fruit geometry/shape measurements (such as
`AREA`, `PERIMETER`, `MAJOR_AXIS`, and `ECCENTRICITY`) and
color/statistical features (such as `MeanRR`, `StdDevRG`, `SkewRB`,
`KurtosisRR`, and `ALLdaub4RR`).

## Model Architecture

The ANN is implemented using `torch.nn.Sequential` with:

  Layer            Configuration
  ---------------- -------------------
  Input            34 features
  Hidden layer 1   64 neurons + ReLU
  Hidden layer 2   64 neurons + ReLU
  Output layer     7 neurons

The output layer produces scores for the seven classes.
`CrossEntropyLoss` is used as the loss function, and Adam is used as the
optimizer.

## Workflow

1.  Load the dataset with Pandas.
2.  Separate the input features (`X`) and target (`y`).
3.  Encode the target labels using `LabelEncoder`.
4.  Split the data into training and testing sets (80:20,
    `random_state=42`).
5.  Standardize the input features using `StandardScaler` (fit on
    training data; transform test data).
6.  Convert the scaled features and encoded labels into PyTorch tensors.
7.  Create `TensorDataset` and `DataLoader` objects with a batch size of
    32.
8.  Build and train the ANN for 100 epochs.
9.  Evaluate the model on the test set using accuracy.

## Model Training Configuration

-   Framework: PyTorch
-   Loss function: `CrossEntropyLoss`
-   Optimizer: Adam
-   Epochs: 100
-   Batch size: 32
-   Hidden layers: 2
-   Neurons per hidden layer: 64
-   Activation function: ReLU
-   Train/test split: 80% / 20%
-   Random state for split: 42

## Result

The notebook reports the following test-set result:

  Metric                      Result
  --------------------- ------------
  Test samples                   180
  Correct predictions            170
  Test accuracy           **94.44%**

Accuracy is calculated as:

\[ `\text{Accuracy}`{=tex} =
`\frac{\text{Correct Predictions}}{\text{Total Test Samples}}`{=tex}
`\times 100`{=tex} \]

## Project Structure

``` text
Date-Fruit-Classification-ANN/
│
├── ANN_For_Classification.ipynb
├── DateFruit_Dataset.csv
└── README.md
```

## Requirements

Install the required Python libraries:

``` bash
pip install numpy pandas scikit-learn torch jupyter
```

## How to Run

1.  Clone this repository:

    ``` bash
    git clone <your-repository-url>
    ```

2.  Open the project folder:

    ``` bash
    cd Date-Fruit-Classification-ANN
    ```

3.  Make sure the dataset is named `DateFruit_Dataset.csv` and is in the
    same directory as the notebook. The notebook loads it with:

    ``` python
    df = pd.read_csv("DateFruit_Dataset.csv")
    ```

4.  Launch Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

5.  Open `ANN_For_Classification.ipynb` and run the cells.

## Technologies Used

-   Python
-   NumPy
-   Pandas
-   Scikit-learn
-   PyTorch
-   Jupyter Notebook

## Notes

-   The reported accuracy is the result recorded in the provided
    notebook; results may vary if the training process or random
    initialization changes.
-   The notebook uses the test set for final accuracy evaluation. No
    separate validation set is defined in the notebook.
