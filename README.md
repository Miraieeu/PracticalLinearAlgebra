# 📚 Rangkuman: Practical Linear Algebra for Data Science

Repositori ini memuat implementasi dan catatan berdasarkan buku **"Practical Linear Algebra for Data Science: From Core Concepts to Applications Using Python"** oleh Mike X Cohen. Buku ini mendobrak metode pembelajaran abstrak konvensional dan berfokus pada aljabar linear modern yang dapat langsung diterapkan dalam kode pemrograman untuk memecahkan masalah nyata di dunia *data science* dan *machine learning*. Walaupun judul buku menggunakan Python, pada repositori ini kami mengimplementasikannya menggunakan **Julia** untuk performa komputasi ilmiah yang tinggi.

Daftar isi *notebook* / bab teoritis di bawah ini merangkum setiap materi secara mendalam, dilengkapi dengan snippet kode:

---

## 📖 Daftar Bab & Konsep Teoretis beserta Implementasi Julia

### Bab 1: Introduction
Bab ini memperkenalkan perbedaan antara aljabar linear tradisional (yang penuh dengan pembuktian abstrak) dan aljabar linear modern yang bertumpu pada komputasi. Aljabar linear modern adalah dasar arsitektur algoritmik komputer masa kini. Pemahaman matematis di buku ini dibangun melalui intuisi pemrograman dan visualisasi (*"soft proofs"*) ketimbang pembuktian formal.

### Bab 2: Vectors, Part 1
Vektor adalah susunan angka yang memiliki **dimensi** (jumlah elemen) dan **orientasi** (baris atau kolom). 
*   **Geometri Vektor:** Diinterpretasikan sebagai garis lurus yang memiliki panjang (*magnitude*) dan arah yang berawal dari titik asal (*origin*).
*   **Operasi Dasar:** Mencakup penjumlahan (*element-wise*), perkalian skalar, dan *transpose*.
*   **Dot Product:** Perkalian *dot* menjumlahkan hasil kali elemen-elemen bersesuaian, dan menghasilkan bilangan skalar (tunggal).
*   **Dekomposisi Vektor Ortogonal:** Suatu vektor dapat dipecah menjadi dua komponen (sejajar dan tegak lurus).

**Contoh Implementasi: Menghitung Norm dan Penjumlahan Vektor**
```julia
using LinearAlgebra

# Definisi vektor
vec_a = [3, 4]
vec_b = [5, -2]

# Penjumlahan Vektor
hasil_tambah = vec_a + vec_b
println("Hasil Penjumlahan: ", hasil_tambah)

# Menghitung panjang vektor (Norm L2)
function hitung_norm(vektor)
    return sqrt(sum(vektor .^ 2))
end
println("Panjang vec_a: ", hitung_norm(vec_a))
```

### Bab 3: Vectors, Part 2
Membahas himpunan vektor (koleksi vektor) dan konsep fundamental penyusunan ruang data.
*   **Kombinasi Linear Terbobot (*Linear Weighted Combination*):** Mengalikan kumpulan vektor dengan skalar dan menjumlahkannya.
*   **Independensi Linear:** Suatu himpunan vektor disebut independen jika tidak ada vektor yang dapat dibentuk dari kombinasi vektor lainnya.
*   **Subspace & Span:** *Span* adalah semua vektor yang bisa dicapai oleh kombinasi linear.

**Contoh Implementasi: Kombinasi Linear**
```julia
# Bobot skalar dan komponen vektor
skalar_bobot = [2, -1, 4]
kumpulan_vektor = [[2, 3, 1], [0, -2, 5], [-1, 4, 2]]

# 1. Kalikan masing-masing vektor dengan skalarnya
vektor_terbobot = [skalar_bobot[i] .* kumpulan_vektor[i] for i in 1:length(kumpulan_vektor)]

# 2. Jumlahkan semuanya untuk mendapatkan Kombinasi Linear
hasil_kombinasi_linear = sum(vektor_terbobot)
println("Hasil Kombinasi Linear: ", hasil_kombinasi_linear)
```

### Bab 4: Vector Applications
Aplikasi nyata dari vektor dalam pengolahan data:
*   **Korelasi dan *Cosine Similarity*:** Korelasi Pearson sejatinya adalah operasi *dot product* yang telah dinormalisasi.
*   **Time Series Filtering:** Deteksi fitur melalui penyaringan (*filtering*).
*   **K-Means Clustering:** Pemisahan klaster tak berlabel dengan mencari jarak *Euclidean*.

**Contoh Implementasi: Pearson Correlation & Cosine Similarity**
```julia
using Statistics, LinearAlgebra

function korelasi_dan_kosinus(vec_a, vec_b)
    rata_a = mean(vec_a)
    rata_b = mean(vec_b)
    norm_a = vec_a .- rata_a
    norm_b = vec_b .- rata_b

    # Rumus Pearson = Dot product vektor yang dinormalisasi mean-nya
    pearson_corr = dot(norm_a', norm_b) / (norm(norm_a) * norm(norm_b))

    # Rumus Cosine Similarity = Dot product vektor aslinya
    cosine_sim = dot(vec_a, vec_b) / (norm(vec_a) * norm(vec_b))

    return pearson_corr, cosine_sim
end
```

### Bab 5: Matrices, Part 1
Matriks bertindak sebagai kumpulan persamaan, representasi geometri, maupun tabel data *observation-by-features*.
*   **Tipe Khusus Matriks:** Diagonal, identitas, simetris, dan segitiga.
*   **Operasi Matriks:** Penjumlahan, perkalian skalar, dan ***Shifting***.
*   **Perkalian Matriks Standar:** Matriks dikalikan dengan cara mengoperasikan *dot product* baris matriks kiri dengan kolom matriks kanan.

**Contoh Implementasi: Aturan Transposisi Berantai**
```julia
K = rand(1:100, 2, 4)
O = rand(1:100, 4, 3)
P = rand(1:100, 3, 5)
I = rand(1:100, 5, 2)

# Mengalikan K*O*P*I lalu men-transpose keseluruhan hasilnya
kopi_ditranspose = transpose(K * O * P * I)

# Masing-masing di-transpose DULU, lalu dikalikan dengan urutan TERBALIK
K_T, O_T, P_T, I_T = transpose(K), transpose(O), transpose(P), transpose(I)
ipok_perkalian = I_T * P_T * O_T * K_T

println("Aturan 'KOPI == IPOK' (Reversed Order Transposition) TERBUKTI BENAR? ", ipok_perkalian == kopi_ditranspose)
```

### Bab 6: Matrices, Part 2
*   **Ruang Matriks (*Matrix Spaces*):** Matriks memiliki *column space*, *row space*, dan *null space*.
*   **Rank:** Dimensi ruang maksimal dari kolom atau baris yang saling independen secara linear.
*   **Determinan:** Skalar khusus untuk matriks persegi.

**Contoh Implementasi: Identitas Rank dengan Transposisi**
```julia
using LinearAlgebra

Mat_Z = rand(6, 4)
Mat_Z_T = transpose(Mat_Z)

println("Rank Matriks Z         = ", rank(Mat_Z))
println("Rank Matriks Z^T       = ", rank(Mat_Z_T))
println("Rank Matriks Z^T * Z   = ", rank(Mat_Z_T * Mat_Z))
println("Rank Matriks Z * Z^T   = ", rank(Mat_Z * Mat_Z_T))
# Keempat rank ini akan selalu sama!
```

### Bab 7: Matrix Applications
*   **Matriks Kovarians Data Multivariat:** Matriks ini menampung relasi *pair-wise* keseluruhan fitur data ($X^T X$).
*   **Transformasi Geometrik:** Perkalian *matrix-vector* bisa merotasi, meregangkan, hingga menganimasikan titik-titik koordinat spasial.
*   **Deteksi Fitur Gambar:** Operasi konvolusi di 2 dimensi menggunakan "Hadamard multiplication".

**Contoh Implementasi: Matriks Transformasi Geometrik 2D**
```julia
# Mesin Pengubah Bentuk (Matriks Transformasi: Efek geser dan perbesar sumbu Y)
matriks_transformasi = [1.5  0.8 ;
                        0.2  1.8]

# xy_gelombang * matriks_transformasi akan mentransformasikan koordinat!
```

### Bab 8: Matrix Inverse
Invers matriks ($A^{-1}$) ibarat operasi pembagian dalam aljabar; $A^{-1}A$ akan menghasilkan Identitas ($I$).
*   **Syarat Invers:** Matriks berinvers murni (penuh) haruslah persegi dan *full-rank*.
*   **Moore-Penrose Pseudoinverse:** Bila matriks berbentuk *rectangular* atau *singular*, kita menggunakan *pseudoinverse* ($A^+$).

### Bab 9: Orthogonal Matrices and QR Decomposition
*   **Matriks Ortogonal:** Matriks ($Q$) yang kolom-kolomnya saling tegak lurus dan memiliki magnitudo 1 ($Q^{-1} = Q^T$).
*   **Dekomposisi QR:** Memecah suatu matriks acak $A$ menjadi $Q$ (matriks ortogonal) dan $R$ (matriks segitiga atas). Sangat stabil untuk komputasi invers.

**Contoh Implementasi: Invers dengan QR Decomposition**
```julia
matriks_uji = rand(Float64, 7, 7)

# Hitung invers pakai QR (Jauh lebih stabil dari adjoin/kofaktor)
# Rumus: R^-1 * Q^T
Q_mat, R_mat = qr(matriks_uji)
invers_qr = inv(R_mat) * transpose(Matrix(Q_mat))
```

### Bab 10: Row Reduction and LU Decomposition
*   **Reduksi Baris & Eliminasi Gaussian:** Transformasi matriks padat ke bentuk *upper-triangular*.
*   **Dekomposisi LU:** Dekomposisi struktural di mana matriks $A$ direpresentasikan sebagai hasil perkalian matriks *Lower-triangular* ($L$) dan *Upper-triangular* ($U$).

**Contoh Implementasi: Rahasia Determinan via LU**
```julia
mat_acak = randn(Float64, 6, 6)
F_lengkap = lu(mat_acak)
mat_U = F_lengkap.U
mat_P = F_lengkap.P  # Matriks Permutasi

# Determinan dari perkalian diagonal U dikali determinan P
det_manual_lu = det(mat_P) * prod(diag(mat_U))
println("Sama dengan bawaan julia? ", isapprox(det_manual_lu, det(mat_acak)))
```

### Bab 11: General Linear Models and Least Squares
Kerangka kerja statistika sentral dipresentasikan melalui **General Linear Models (GLM)** dengan rumus $X\beta = y$.
*   **Least Squares:** Memecahkan model dengan meminimalkan kuadrat sisa deviasi. Secara aljabar, $\beta = (X^T X)^{-1} X^T y$.

**Contoh Implementasi: Least Squares (Normal Equation)**
```julia
mat_X = rand(20, 2) # Matriks Desain
nilai_y = rand(20)

mat_XT = transpose(mat_X)
# Rumus: (X^T * X)^-1 * X^T * y
beta_manual = inv(mat_XT * mat_X) * mat_XT * nilai_y

# Atau menggunakan fungsi bawaan Julia:
beta_julia = mat_X \ nilai_y 
```

### Bab 12: Least Squares Applications
Aplikasi empiris teknik GLM:
*   **Memprediksi Data:** Menggunakan desain matriks yang menyertakan pengamatan dan *intercept*.
*   **Multikolinearitas & Regularisasi:** Adanya kolom redundan membuat model tidak tertangani secara mulus (multikolinearitas). Solusinya, dilakukan *regularization* (*Ridge* / *Lasso*).
*   **Regresi Polinomial:** Mendesain kolom matriks prediktor menjadi nilai yang dipangkatkan ($x^1, x^2, x^3, ...$).

### Bab 13: Eigendecomposition
*Eigendecomposition* mengungkapkan "jiwa" rahasia suatu matriks persegi.
*   **Eigenvalues ($\lambda$) & Eigenvectors ($v$):** Rumusnya adalah $Av = \lambda v$. Ketika vektor eigen dikalikan dengan matriksnya, vektor ini tidak akan berpindah arah, ia hanya memanjang/memendek.
*   **Properti Spesial Matriks Simetris:** Memiliki nilai eigen riil dan vektor-vektor eigen yang saling ortogonal 100%.

### Bab 14: Singular Value Decomposition (SVD)
SVD adalah bentuk generalisasi paripurna yang bisa mendekomposisi matriks ukuran **apa saja**. Rumus $A = U\Sigma V^T$.
*   $U$: basis ortonormal vektor singular kiri.
*   $\Sigma$: *Singular Values* (dominan "volume" varians tiap komponen).
*   $V$: basis vektor singular kanan.

### Bab 15: Eigendecomposition and SVD Applications
Tiga pilar *Data Science* yang mengandalkan turunan eigen dan SVD:
*   **Principal Components Analysis (PCA):** Transformasi basis koordinat untuk menyoroti arah korelasi varians terbesar.
*   **Linear Discriminant Analysis (LDA):** Mencari rasio varians antara dan di dalam kategori data.
*   **Low-Rank Approximations / Denoising:** Kompresi dan menyaring (*denoise*) dengan membuang matriks SVD kecil.

### Bab 16: Python / Julia Tutorial
Sebagai pelengkap teknis, kode-kode dalam repositori ini menyesuaikan ekosistem pustaka sains linear dengan bahasa modern yang lebih cepat seperti **Julia** (menggunakan `LinearAlgebra`, `Statistics`, `Plots`) untuk menerjemahkan rumusan analitik matriks ke solusi komputasional yang performan.

***

> **Catatan Implementasi Repositori:**
> Rangkuman konsep teoretis ini dirancang sebagai pendamping eksplorasi *Jupyter Notebook* secara berurutan. Setiap kode dalam *repository* ini bersumber dari landasan aljabar linear pada daftar di atas dan siap untuk dieksplorasi.
