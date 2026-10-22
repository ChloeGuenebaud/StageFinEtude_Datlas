[readme_md.md](https://github.com/user-attachments/files/33814912/readme_md.md)
# Projet de Modélisation Simplifiée de la Dérive de Glace

Ce projet a été réalisé dans le cadre de mon stage de fin d'études par **Chloé Guenebaud**, encadrée par **Florian Le Guillou** au sein de l'entreprise **Datlas**. 

Il s'inscrit dans une démarche de modélisation simplifiée de la glace de mer (banquise), en étudiant les relations dynamiques entre la vitesse de dérive de la glace, le vent atmosphérique et les courants océaniques. Les données utilisées proviennent de la simulation numérique haute résolution **NANUK12** pour la glace et l'océan, et des réanalyses **ERA5** pour le vent.

---

## 📂 Structure du Projet

Le dépôt contient un ensemble de scripts et de notebooks Jupyter permettant d'explorer, d'inverser et de valider les différents modèles dynamiques.

```text
├── maeda_methods.py
├── MaedaNANUK_cas1.ipynb
├── MaedaNANUK_cas2.ipynb
├── MaedaNANUK_cas3.ipynb
├── MaedaNANUK_cas1_comparaison_courants_uos&geostr.ipynb
├── MaedaNANUK_cas1_filtrage_uos.ipynb
├── MaedaNANUK_cas1_filtrage_geostr.ipynb
└── MaedaNANUK_plots.ipynb
```

---

## 🛠️ Fichiers et Scripts Principaux

### 1. `maeda_methods.py`
Fichier central regroupant toutes les fonctions de calcul, d'inversion des paramètres, de décomposition polaire (facteurs d'amplitude $A, B$ et angles de déviation $\theta, \phi$) ainsi que les fonctions de filtrage spatial et de validation croisée.

---

## 📊 Notebooks d'Exploration et de Premiers Modèles (Sans Validation Croisée)
Ces trois notebooks permettent d'étudier en détail les paramètres et les formulations physiques fondamentales du système :

* **`MaedaNANUK_cas1.ipynb`** : Implémentation du modèle original issu du papier Maeda et al. (2020), qui relie la vitesse de la glace à la vitesse du vent via un facteur d'amplitude $A$, un angle de déviation $\theta$, et une contribution moyenne du courant océanique $\mathbf{C} = (\overline{c_u}, \overline{c_v})$ :
  $$\begin{pmatrix} U_i \\ V_i \end{pmatrix} = A \begin{pmatrix} \sin\theta & -\cos\theta \\ \cos\theta & \sin\theta \end{pmatrix} \begin{pmatrix} u_i \\ v_i \end{pmatrix} + \begin{pmatrix} \overline{c_u} \\ \overline{c_v} \end{pmatrix}$$

* **`MaedaNANUK_cas2.ipynb`** : Variante du modèle **sans les courants océaniques**, formulée par :
  $$\mathbf{U}_i = A R(\theta)\mathbf{U}_a$$

* **`MaedaNANUK_cas3.ipynb`** : Modèle formulé sous l'hypothèse que le résidu associé aux courants est constant entre deux pas de temps consécutifs. Le calcul s'effectue de manière trigonométrique similaire au cas 2, mais appliqué aux différences temporelles de vecteurs ($\mathbf{U}_{t+1} - \mathbf{U}_t$).

---

## 🔍 Analyse et Comparaison des Courants

* **`MaedaNANUK_cas1_comparaison_courants_uos&geostr.ipynb`** : 
  Compare directement les courants océaniques bruts aux résultats générés par le modèle, sans passer par la validation croisée.

---

## 🎯 Modèles Finaux : Validation Croisée et Filtrage Spatial

Pour s'affranchir du surajustement (overfitting) et se rapprocher de conditions opérationnelles plus réalistes, ces notebooks mettent en œuvre une **validation croisée temporelle bloquée** associée à un **filtrage spatial gaussien** des paramètres cartésiens ($\beta_1, \beta_2, \gamma_1, \gamma_2$) :

* **`MaedaNANUK_cas1_filtrage_uos.ipynb`** : 
  Évaluation robuste utilisant les **courants océaniques totaux** issus de la simulation NANUK12 à travers différentes déclinaisons de complexité dynamique (du cas 1.1 au cas 1.5, avec des degrés de liberté croissants pour le couplage vent/courant).

* **`MaedaNANUK_cas1_filtrage_geostr.ipynb`** : 
  Évaluation similaire mais utilisant exclusivement les **courants géostrophiques**. Contrairement aux courants totaux, les courants géostrophiques constituent les seuls termes directement **observables** en pratique. L'analyse met en évidence des coefficients de détermination ($R^2$) globalement plus faibles, soulignant l'importance critique des composantes agéostrophiques dans la dynamique de la banquise.

---

## 🎨 Visualisation

* **`MaedaNANUK_plots.ipynb`** : 
  Notebook utilitaire ("bricolage") centralisant la génération des graphiques, cartes spatiales et courbes de performance pour la restitution des résultats.
