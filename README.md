# Pneumonie vs. normal pe radiografii toracice, cu SVD

Pentru fiecare clasă se calculează SVD a matricei de imagini. O imagine nouă primește clasa
al cărei subspațiu o aproximează cel mai bine (reziduu minim).

## Rulare
    pip install -r requirements.txt
    python svd_xray.py --date data

Structura datelor: `data/{train,test}/{NORMAL,PNEUMONIA}/`.

Date folosite: folderele NORMAL și PNEUMONIA din https://github.com/ChethaniCharmi/HygieaDataset
(colecție publicată de un terț; imaginile nu sunt incluse aici).

## Rezultate (test, 138 + 138 imagini)
k = 50, acuratețe 72,5%, sensibilitate 96,4%, specificitate 48,6%.

Proiect didactic. Nu este un instrument de diagnostic.
