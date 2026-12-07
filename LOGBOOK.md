# Log book

## 23.11.2026
- [x] Start the project
- [x] Interview with supervisor
- [x] Received ICP data
- [x] Read [AlphaEarth Foundations research paper](docs/2507.22291v2.pdf)
- [x] Watched [Deepmind's conference about AEF](https://www.youtube.com/watch?v=1oiyyIloqxo)
- [x] Found [Google Earth Engine](https://earthengine.google.com/) to manipulate their data

## 24.11.2026
- [x] Registered on Earth Engine
- [x] Imported ICP data and docs
- [x] Project architecture setup
- [x] Set the main objectives
- [x] Pulled and explored the [icp-forest-xai](https://github.com/simlab-vs/icp-forest-xai) repository
- [x] Explored the Earth Engine capabilities

## 25.11.2026
- [~] Follow the Satellite embedding dataset tutorial from Google (NOT COMPLETE)
- [x] Mess with EE and ICP dataset (AEF/ICP_playground.ipynb) to create a first intuition
- [x] goal : have a good understanding on how to integrate them into the project + some plots would be great

## 26.11.2026
- [x] Finish the Satellite embedding dataset tutorial from Google
- [x] Deepen the available data knowledge (intuition + statistical analysis)
- [x] Write a clear list of what data should be kept and what should be pruned
> `cpf-level2_cleaned.parquet` contains only data until end of 2016. Since AEF embeddings start in 2017, there are two choices : 
> 1. switch to the csv files -> have to check for preprocessing;
> 2. don't compare the absolute values but work on differentials -> reduce the time dependence
- [x] Adapted the preprocessing to concatenate datas from csv files

## 27.11.2026
- [x] State report
- [x] Fixed next steps


## 30.11.2026 + 01.12.2026
- [x] Only load AEF patches related to ICP observation points
- [x] Correlation matrix (pearson and spearman) on the AEF embeddings
- [ ] Looked for other works / papers 
    - [ ] forest coverage
    - [x] species classification

1. embeddings correlations

   <p align="left">
     <img src="res/AEF_embeddings_corr.png" width="600" alt="Embeddings correlations">
   </p>

2. summary

   <p align="left">
     <img src="res/AEF_embeddings_corr_summary.png" width="600" alt="Embeddings correlations summary">
   </p>

3. hist

   <p align="left">
     <img src="res/AEF_embeddings_corr_hist.png" width="600" alt="Embeddings correlations histogram">
   </p>

4. matrix

   <p align="left">
     <img src="res/AEF_embeddings_corr_matrix.png" width="600" alt="Embeddings correlations matrix">
   </p>


> - As expected, most of the embeddings are moderately corrolated one to antoher. 
> - Some stand out with a relatively low mean absolute corr ~ 0.15.
> - Pearson and spearman show similar correlations. 
> - Max mean absolute error is ~ 0.38 for both spearman and pearson. <br>

- The information is spread amoung most of the embeddings.
- These results imply that no obvious cut can be done to prune inputs from AEF.

## 02.12.2026
- [x] Found the [ESA Worldcover](https://esa-worldcover.org/en) data set
    - Reference for the Forest coverage model
    - Accessible directly from the Earth Engine API
- [x] Performed multiple statistical analysis
    - Correlations between each AEF embedding and forest coverage

        <p align="left">
          <img src="res/AEF_embeddings_forest_coverage_corr.png" width="600" alt="Correlation between AEF embeddings and forest coverage">
        </p>

    - PCA on the two main components

        <p align="left">
          <img src="res/AEF_embeddings_forest_coverage_PCA.png" width="600" alt="PCA of AEF embeddings colored by forest coverage">
        </p>

- [x] Two prediction models : Logistic and Random Forest
    - Both have excellent results

| model | accuracy | f1_macro |
| :--- | ---: | ---: |
| logistic | 0.993639 | 0.993563 |
| random_forest | 0.980916 | 0.980679 |

| Logistic regression | Random Forest |
| :--- | :--- |
| <img src="res/model_logistic_forest_coverage_conf_matrix.png" width="350" alt="Logistic regression confusion matrix"> | <img src="res/model_rf_forest_coverage_conf_matrix.png" width="350" alt="Random Forest confusion matrix"> |

> The fact that the logistic model outperforms the random forest is a good indicator that the embeddings contain the information flat, without nested non-linear relations.

## 03.12.2026 - 04.12.2026

- [x] Built a 2017–2024 ICP dataset from the crown condition (CC) and growth (GR) surveys
  - Used SI-TCO to link tree ids across surveys and added rounded + precise plot coordinates
- [x] Extracted the 64 annual AEF embedding dimensions averaged over 50 × 50 m patches centred on precise plot coordinates

## 05.12.2026

- [x] Split the data by plot ID -> All years from a plot stay in the same set
- [x] Compared a mean baseline, logistic regression, random forest, and a small dense network for composition prediction

## 06.12.2026
- [x] Trained separate classifiers for the dominant taxon per plot-year
- [x] Compared the dominant-taxon results with [Wang et al.'s AEF study](docs/Evaluating_the_Efficacy_of_AlphaEarth_Embeddings_for_Tree_Species_Mapping_in_Complex_Terrain.pdf) 

> - The main challenge is the non-diversity in the data. Most of the observed trees belong to few species.
> - Random forest and logistic regression still show better results than baseline for both composition and dominant predictions. 
> - The comparison to the Wang et al.'s AEF study cannot be made as-is. In the study, reference plots are kept if there is 65% or more of the dominant specie.

## TODO 08.12.2026
- [ ] Split trees by type and not species - ref. to the icp-forest-xai paper separation
  - Train a class. model on that
- [ ] Remove temporal aspect : aggregate plots over time and perform prediction on those aggregations




## TODO undefined
- [x] Merge / bind both sides results
- [x] Align the ICP and AEF data spatially and temporally.
- [x] Assess correlations between AEF embedding components.
- [x] Assess relationships AEF embeddings - forest cover + classification model.
- [~] Assess relationships AEF embeddings - tree species + classification model.
- [ ] Assess relationships (diff) AEF embeddings - defoliation + regression model.
- [ ] Assess relationships (diff) AEF embeddings - growth + regression model.

