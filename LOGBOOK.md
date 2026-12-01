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
![embeddings correlations image](res/AEF_embeddings_corr.png)

2. summary
![embeddings correlations summary image](res/AEF_embeddings_corr_summary.png)

3. hist
![embeddings correlations hist image](res/AEF_embeddings_corr_hist.png)

4. matrix
![embeddings correlations matrix image](res/AEF_embeddings_corr_matrix.png)


> - As expected, most of the embeddings are moderately corrolated one to antoher. 
> - Some stand out with a relatively low mean absolute corr ~ 0.15.
> - Pearson and spearman show similar correlations. 
> - Max mean absolute error is ~ 0.38 for both spearman and pearson. <br>

- The information is spread amoung most of the embeddings.
- These results imply that no obvious cut can be done to prune inputs from AEF.

## TODO undefined
- [x] Merge / bind both sides results
- [x] Align the ICP and AEF data spatially and temporally.
- [x] Assess correlations between AEF embedding components.
- [ ] Assess relationships AEF embeddings - forest cover + classification model.
- [ ] Assess relationships AEF embeddings - tree species + classification model.
- [ ] Assess relationships (diff) AEF embeddings - defoliation + regression model.
- [ ] Assess relationships (diff) AEF embeddings - growth + regression model.

