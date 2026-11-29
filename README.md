# Predicció del risc de dificultats de salut mental en menors (SDQ, ESdE 2023)

Model de classificació que estima la probabilitat que un menor de 4 a 14 anys puntuï en el rang de risc del qüestionari **SDQ** (*Strengths and Difficulties Questionnaire*). Fa servir variables d'estil de vida, salut física, ús de serveis sanitaris i entorn familiar de l'**Enquesta de Salut d'Espanya 2023** (Ministeri de Sanitat i INE).

**Resultat principal:** amb les dades del test retingut, els models basats en arbres assoleixen un ROC-AUC d'entre **0.76 i 0.78**, amb intervals de confiança del 95% d'aproximadament [0.70, 0.83]. Un model de referència que només coneix l'edat, el sexe i la comunitat autònoma n'obté 0.65. Hi ha senyal predictiu real, però és moderat. Per detectar el 75-80% dels casos de risc cal marcar gairebé la meitat dels menors, i només 1 de cada 5 alertes correspon a un cas real. **No és una eina clínica.** És un exercici d'anàlisi sobre dades d'enquesta.

---

## 1. Dades

| | |
|---|---|
| Font | [Encuesta de Salud de España 2023](https://www.sanidad.gob.es/estadEstudios/estadisticas/encuestaSaludEspana/home.htm), microdades processades per l'INE |
| Fitxers | `ESdEmenor_2023.tab` (qüestionari del menor), `ESdEhogar_2023.tab` (qüestionari de la llar) i els dissenys de registre `dr_ESdEmenor_2023.xlsx` i `dr_ESdEhogar_2023.xlsx` |
| Mostra analitzada | 2.731 menors de 4 a 14 anys amb l'SDQ complet |

Les microdades **no s'inclouen al repositori**. Descarrega-les en format CSV/TAB de la pàgina de la ESdE 2023 del Ministeri de Sanitat i desa-les a `data/`. El Ministeri ha revisat els fitxers diverses vegades (IMC del menor l'1/09/2025, fitxer de llar el 16/10/2025 i el 16/04/2026), així que una altra versió pot donar xifres lleugerament diferents.

### Variable objectiu

L'SDQ el respon un adult informant (normalment el pare o la mare). El *Total Difficulties Score* (TDS, de 0 a 40) suma quatre subescales de 0 a 10:
símptomes emocionals (`MSALMENT1`), problemes de conducta (`MSALMENT2`), hiperactivitat (`MSALMENT3`) i problemes amb els companys (`MSALMENT4`).

`y = 1` si TDS ≥ 14, que correspon al rang límit més l'anormal de la versió per a pares (Goodman). La prevalença és de l'**11,97%** sense ponderar i de l'**11,92%** ponderada amb el factor d'elevació `FACTORMENOR`.

L'SDQ només s'administra de 4 a 14 anys. A partir dels 15, els menors responen el qüestionari d'adults.

---

## 2. Metodologia

**Neteja de codis de no-resposta.** Es llegeixen dels dissenys de registre oficials (`src/codebook.py`), variable per variable: "No sabe", "No contesta" i "No consta". També es recodifiquen les escales per fer-les interpretables: Sí/No passa a 1/0, i els problemes de l'habitatge van de 0 (gens) a 2 (molt). Una versió anterior feia servir una heurística ("un 9 en una variable amb 10 valors o menys és un absent") que esborrava valors reals, com ara el codi 9 = *estudis universitaris* del nivell educatiu.

**Exclusió de variables que filtren l'objectiu.** S'eliminen:
- les subescales SDQ, la conducta prosocial (`MSALMENT5`) i la qualitat de vida (`MCALVIDA`);
- els diagnòstics previs de trastorn de conducta/hiperactivitat, de trastorn mental i de TEA (`B2_6*`, `B2_7*`, `B2_9*`);
- la limitació per problemes crònics i el tipus de problema (`B3m`, i `B4m`, que inclou la categoria "Mental");
- els tranquil·litzants i els "altres medicaments" (`H2_7*`, `H2_15*`, on cauria la medicació per al TDAH);
- les visites a psicòleg o psiquiatre i la falta d'atenció de salut mental (`F8_2m`, `I4_4m`).

**Variables derivades,** calculades fila a fila sense imputar:
- hores de pantalla setmanals i de cap de setmana. `K3bm` i `K4bm` només s'informen quan la resposta a `K3m`/`K4m` és "una hora o més"; si no, valen 0 o 0,5 h;
- ràtio pantalles/son;
- dèficit de son respecte de la recomanació per edat;
- menors per adult a la llar;
- índex de dieta poc saludable, a partir de les freqüències setmanals de 4 aliments "saludables" i 4 de "poc saludables".

**Protocol d'avaluació** (`run_experiments.py`). Cap decisió es pren mirant el test:
1. Partició estratificada 80/20 (2.184 / 547 menors; 65 positius al test).
2. Selecció de columnes amb ≤ 50% d'absents, calculada només amb el train (143 variables).
3. Tota la imputació i codificació es fa dins dels pipelines (`src/models.py`), de manera que s'ajusta a cada plec.
4. Validació creuada estratificada de 5 plecs al train. Amb les prediccions *out-of-fold* es fixen dos llindars: el que maximitza l'F1 i el de cribratge (recall ≥ 75%).
5. Cada model s'entrena amb tot el train i s'avalua **una sola vegada** al test amb aquests llindars. Els intervals de confiança es calculen amb bootstrap estratificat (2.000 rèpliques).

**Hiperparàmetres.** `tune.py` fa una cerca bayesiana (Optuna, TPE) que maximitza el PR-AUC de validació creuada **només amb el train** i desa el resultat a `reports/best_params.json`. Sense aquest fitxer, els models es fan servir amb paràmetres per defecte i el nom ho indica.

**Models:**
- referència (regressió logística només amb edat, sexe i CCAA);
- regressió logística L2;
- Random Forest;
- HistGradientBoosting;
- LightGBM, amb particions categòriques natives;
- XGBoost;
- un *ensemble* de mitjana de probabilitats amb pesos iguals fixats a priori.

El desbalanceig de classes es tracta amb `class_weight="balanced"` o `scale_pos_weight`.

---

## 3. Resultats

Test retingut: 547 menors, 65 positius. Un classificador aleatori té un PR-AUC igual a la prevalença, 0,119. La taula completa, també amb els resultats de CV, es genera automàticament a [`reports/results.md`](reports/results.md).

| Model | ROC-AUC [IC 95%] | PR-AUC [IC 95%] | Cribratge: recall / precisió / % marcats |
|---|---|---|---|
| Referència: edat, sexe, CCAA | 0.653 [0.581, 0.719] | 0.203 [0.155, 0.282] | 0.75 / 0.15 / 59% |
| Regressió logística L2 | 0.722 [0.648, 0.787] | 0.310 [0.230, 0.435] | 0.77 / 0.18 / 51% |
| Random Forest (Optuna) | 0.761 [0.691, 0.822] | 0.348 [0.259, 0.478] | 0.75 / 0.20 / 44% |
| HistGradientBoosting (per defecte) | 0.771 [0.698, 0.834] | 0.411 [0.310, 0.528] | 0.80 / 0.21 / 45% |
| LightGBM (Optuna) | 0.766 [0.696, 0.826] | 0.403 [0.298, 0.521] | 0.71 / 0.20 / 42% |
| XGBoost (Optuna) | 0.777 [0.708, 0.835] | 0.364 [0.273, 0.486] | 0.82 / 0.21 / 46% |
| Ensemble LGBM + XGB + RF | 0.772 [0.702, 0.832] | 0.390 [0.292, 0.522] | 0.74 / 0.20 / 45% |

Hiperparàmetres afinats amb Optuna (100 intents per model, PR-AUC de CV només al train). La columna de cribratge fa servir el llindar fixat amb les prediccions OOF perquè el recall fos ≥ 75%; al test el recall obtingut varia entre 0.71 i 0.82.

![Corbes ROC i PR](reports/model_performance_curves.png)

**Lectura:**
- Les variables de l'enquesta aporten informació més enllà de la demografia: el ROC-AUC passa de 0.65 a 0.77.
- Amb 65 positius al test, els intervals són amples i se solapen entre tots els models de tipus arbre. No es pot afirmar que un sigui millor que un altre.
- L'afinament amb Optuna no millora de manera apreciable els paràmetres per defecte: HistGradientBoosting sense afinar queda al mateix nivell. El límit és la informació que contenen les dades, no la configuració del model.
- L'ensemble té el millor PR-AUC de validació creuada (0.441), però al test no supera els models individuals.
- El punt de cribratge (recall ≈ 0.78) obliga a marcar entre el 45% i el 50% dels menors, amb una precisió aproximada del 20%. Com a eina de cribratge poblacional, aquest cost és alt.

### Variables més associades amb la predicció

![Importància de variables](reports/feature_importance.png)

Les que més pesen són:
- la **salut general percebuda** pel progenitor;
- l'**ús de serveis sanitaris**: el temps des de l'última visita a l'especialista i les visites al logopeda;
- la **higiene i la salut dental**;
- el **son**: hores i dèficit respecte de l'edat;
- l'**activitat física** i alguns hàbits alimentaris.

El model que s'explica es tria pel PR-AUC de validació creuada entre els models individuals. Ha estat el Random Forest, així que el gràfic mostra la importància per permutació: quant cau el PR-AUC del test si es barregen els valors d'una variable. Aquest mètode no indica la direcció de l'associació. El detall és a `reports/feature_importance.csv`. Si el model triat és LightGBM i `shap` està instal·lat, el pipeline fa servir valors SHAP i calcula la direcció com el signe de la correlació de Spearman entre el valor de la variable i el seu SHAP.

---

## 4. Limitacions

- **Associació, no causalitat.** És una enquesta transversal. Que dormir poc o raspallar-se menys les dents s'associï amb més risc no vol dir que en sigui la causa. Moltes d'aquestes variables segurament reflecteixen el nivell socioeconòmic o l'organització familiar.
- **Mateix informant.** El progenitor que respon l'SDQ respon també la salut percebuda, els hàbits i l'ús de serveis. Una part del senyal pot ser la percepció o l'estil de resposta d'aquest adult, no l'estat del menor.
- **Fuga residual via serveis sanitaris.** S'han tret les variables de salut mental explícites, però les visites a l'especialista o al logopeda poden captar menors que ja estan en estudi per dificultats de desenvolupament o de conducta. Això infla el rendiment respecte d'un cribratge real en població sense contacte previ amb el sistema. Una variant sense variables d'ús de serveis seria una comprovació útil.
- **L'objectiu és un cribratge, no un diagnòstic.** TDS ≥ 14 indica risc segons un instrument de cribratge; no equival a un trastorn diagnosticat.
- **Pesos mostrals.** El factor `FACTORMENOR` s'usa per a la prevalença, però no per entrenar ni per avaluar. Les mètriques descriuen la mostra, no la població espanyola.
- **Mida.** 2.731 menors i 327 positius en total. Les diferències entre models es mouen dins del soroll estadístic.
- **Validesa externa.** Una sola onada (2023) i una sola partició train/test. No hi ha validació temporal ni externa.

---

## 5. Com reproduir-ho

```bash
pip install -r requirements.txt
# Desa les microdades i els dissenys de registre a data/
python tune.py            # opcional: Optuna amb CV al train, genera reports/best_params.json
python run_experiments.py # CV, test, informes i gràfics a reports/
```

El quadern [`notebooks/mental_health_minors.ipynb`](notebooks/mental_health_minors.ipynb) executa els mateixos passos amb les mateixes funcions.

## 6. Estructura

```text
├── data/                     # Microdades INE (no versionades)
├── src/
│   ├── codebook.py           # Lectura dels dissenys de registre (codis de no-resposta, descripcions)
│   ├── data_loader.py        # Càrrega, objectiu SDQ, neteja, exclusió de fugues, variables derivades
│   ├── models.py             # Pipelines i models (preprocessament ajustat al train)
│   ├── evaluate.py           # CV amb prediccions OOF, llindars, avaluació al test, bootstrap
│   └── labels.py             # Etiquetes en anglès verificades contra el disseny de registre
├── notebooks/mental_health_minors.ipynb
├── reports/                  # results.md, metrics_summary.json, gràfics, best_params.json
├── tune.py                   # Optimització d'hiperparàmetres (només train)
├── run_experiments.py        # Pipeline complet
└── requirements.txt
```
