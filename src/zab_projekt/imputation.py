import pandas as pd


def impute(df, m, seed, delta_trt1=0, delta_trt2=0):
    """Tworzy m kompletnych zbiorów danych metodą imputacji wielokrotnej.

    SZKIELET: funkcja jeszcze nie jest zaimplementowana.

    Argumenty:
        df: ramka danych (pandas.DataFrame) z kolumnami Y_T1, Y_T2, TRT, X1,
            X2, także z wierszami z brakami danych. Oryginalna ramka nie jest
            zmieniana. TRT ma kody z polecenia: 1 = grupa badana,
            2 = grupa kontrolna.
        m: liczba imputacji, czyli ile zbiorów funkcja zwraca.
        seed: ziarno generatora liczb losowych. To samo ziarno i te same dane
            dają te same wyniki.
        delta_trt1: przesunięcie dodawane do UZUPEŁNIONYCH wartości Y_T2
            w grupie TRT = 1 (w jednostkach Y_T2). 0 oznacza scenariusz MAR.
        delta_trt2: to samo dla grupy TRT = 2.

    Zwraca:
        Listę m ramek pandas.DataFrame bez braków w zmiennych modelu ANCOVA.
        W każdej ramce CHG = Y_T2 - Y_T1.

    Założenia:
        - Wartości zaobserwowane nie są zmieniane.
        - Delta jest dodawana tylko do uzupełnionych wartości Y_T2, po
          wylosowaniu imputacji. Losowanie nie zależy od delty, więc przy
          delta_trt1 = 0 i delta_trt2 = 0 wynik odpowiada scenariuszowi MAR.
        - CHG jest liczone po imputacji.
    """
    raise NotImplementedError("impute() to na razie tylko szkielet.")