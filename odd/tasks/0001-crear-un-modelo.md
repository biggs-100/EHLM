# crear-un-modelo

## Requirements (verbatim, from the user)
R1 · "Crear un modelo propio que reinvente el paradigma y sea eficiente, barato y no pesado"

## Done when
- La celda propuesta supera a atención y DeltaNet en recuerdo asociativo a igual tamaño de estado en esta máquina
- El segmentador mide mejor compresión que BPE en español, código y JSON sobre un corpus de prueba

## Steps
- [x] T1 · Medir el segmentador por entropía contra BPE en español, código y JSON en CPU   R1 · route:inline · tree:43b34d254e9063b824a42312329c57756c9d3d61
- [x] T2 · Afinar los umbrales del segmentador contra BPE en español, código y JSON   R1 · route:inline · tree:b61a7ba4ee787a497c2d4bdf04131871ef12337f
- [x] T3 · Construir el experimento diminuto patch contra BPE con humo de entrenamiento   R1 · route:inline · tree:e35e4244140a364f7bbd916a8cbe2500bb8ab053
- [x] T4 · Correr la comparación patch contra BPE con más pasos en español, código y JSON declarando tiempo y parámetros   R1 · route:inline · tree:1875f3458b9d3b8d5d2092a425fcbfd7afbf2015
- [x] T5 · Estabilizar el entrenamiento con calentamiento y decaimiento de la tasa   R1 · route:inline · tree:c49844d8240cb7b6290f39de7e0573bdb63dc200
- [x] T6 · Medir la curva de bits por byte durante el entrenamiento en español   R1 · route:inline · tree:09562467b2a18b6c9aa2a692cf7187396909ff71
- [x] T7 · Corregir el patch atómico con un encoder compositivo por bytes y un decoder local   R1 · route:inline · tree:8f248b244e852089bfcaeef81cdab2e655f5c05a
- [x] T8 · Medir patches cortos contra el tope actual en el modelo compositivo   R1 · route:inline · tree:c6b992ddc7769409d657637f0be8f97186e68cba
- [x] T9 · Comparar un decoder local transformer causal paralelo contra el GRU secuencial   R1 · route:inline · tree:cae1797a7f1158aa20b1122a70760a900026684a
- [x] T10 · Preentrenar encoder y decoder local como autoencoder antes del entrenamiento conjunto   R1 · route:inline · tree:ea34823c3e8add0cfea0133ff22c10c34b1f015e
- [x] T11 · Medir la dosis de preentrenamiento autoencoder contra pasos conjuntos en español   R1 · route:inline · tree:0b825b61da2c3e82954fcb56206868a71c3fea10
- [x] T12 · Medir el segmentador sobre corpus real en español, código y JSON   R1 · route:inline · tree:031749e1369e44976294ae954fe2424dd5365b70
- [x] T13 · Comparar patch y BPE diminutos sobre corpus real en español   R1 · route:inline · tree:79c7fdd99d0caef784fc41db35f0fc3c0c8a37b0
- [x] T14 · Repetir la comparación sobre corpus real de código y JSON   R1 · route:inline · tree:ddfdf360e136c8337405ee861ec1261e00e39997
- [x] T15 · Preentrenar el compositivo sobre corpus real de código y JSON   R1 · route:inline · tree:26700955f5d5b1927dcb9a8cd5c5bf55d26ce83a
- [x] T16 · Comparar pooling por atención cruzada contra promedio en el encoder de patches   R1 · route:inline · tree:e0777b599c467c3a2777a357b19c3fa85cba6b6e
- [x] T17 · Subir el corpus real a 256 KB y repetir la comparación en español   R1 · route:inline · tree:9eac9ee89c00e23f4fffa08a8d8d29a6dac6240e
- [x] T18 · Repetir la comparación de 256 KB en código y JSON reales   R1 · route:inline · tree:21464b2486a77e2f150aa860bc2dee85daf061c5
- [x] T19 · Dar presupuesto largo al compositivo en español real de 256 KB   R1 · route:inline · tree:fa38765e1e42567a36779a3059ba7d03358d5abd
- [x] T20 · Dar el mismo presupuesto largo a BPE en español real de 256 KB   R1 · route:inline · tree:c852e3d7028ad4067fdb38bbed0d303097711dd9
- [x] T21 · Medir recuerdo asociativo de atención y DeltaNet a igual presupuesto de estado   R1 · route:inline · tree:678d8737ffd74ec00282afd0a90126ac6e09ee64
- [x] T22 · Medir una celda híbrida delta más slots exactos por admisión de error   R1 · route:inline · tree:1f0287f5e38015d7f293294a1ff9e9a057d02838
- [x] T23 · Medir el estado delta cuantizado en int8 a igual presupuesto de bytes   R1 · route:inline · tree:12d991b386a895f89c0099377c547a53ecf2a89c
- [x] T24 · Afinar la expansión no lineal del delta int8 en el benchmark   R1 · route:inline · tree:f86055b4fa9d0f97e53c1c7639db705f7dd299fa
- [x] T25 · Barrer el tamaño de la expansión escasa top-k en el benchmark int8   R1 · route:inline · tree:c88c0619ef2d84227ace617528a294b2bf38ab85
- [x] T26 · Implementar el mezclador delta int8 top-k en PyTorch   R1 · route:inline · tree:40013f48fb2ab52345fef73ceea2c02930e87366
- [x] T27 · Integrar el mezclador delta int8 como trunk opcional del LM diminuto   R1 · route:inline · tree:a9dd8da2fdaf0419e76b555033999aeb7fb91319
- [x] T28 · Comparar trunk transformer y delta int8 en español real de 256 KB   R1 · route:inline · tree:ead015c7c1beee66a57dd9a06a09a4174f08efd7
- [x] T29 · Medir el costo de inferencia a contexto largo entre transformer y delta int8   R1 · route:inline · tree:c3d9cacd2f42e2e65f502449f02db846d2747e85
- [x] T30 · Implementar el escaneo chunkwise del mezclador delta int8   R1 · route:inline · tree:86a73c5380624072419c35cd3ecfe8a311f3acee
- [x] T31 · Usar el escaneo chunkwise en el trunk delta del LM diminuto   R1 · route:inline · tree:7734ae7d8f60adc20a3cfbf86d8ac7e6f818c6b0
- [x] T32 · Repetir la comparación de trunks con la ruta chunkwise   R1 · route:inline · tree:fcb64e8fe991909ee4c9b2e096c90891eaaeebd5
- [x] T33 · Usar el trunk delta int8 en el modelo compositivo de patches   R1 · route:inline · tree:f55538be3a52bbcd3efe222f905fafef6f451de5
- [x] T34 · Medir inferencia a contexto largo del compositivo con ambos trunks   R1 · route:inline · tree:f3e22c22a2dffc8c6490044950317c5741198ebe
- [x] T35 · Medir el tamaño de bloque del escaneo chunkwise en el mezclador   R1 · route:inline · tree:7c602085e7c478f36d659b4406c4e1cc77bd2d2b
- [x] T36 · Medir una línea base donante local con retrieval para decidir el pivote   R1 · route:inline · tree:2e2305f56a16cbc636444b3d4d2581a775368124
- [x] T37 · Conectar retrieval BM25 con segmentación al donante local   R1 · route:inline · tree:3e3eba63b434252dfef17676c10bfdd9b2e12180
- [x] T38 · Mejorar el retrieval con bigramas para frases exactas en español y código   R1 · route:inline · tree:e0454b7c499c778c9dffd9ec3d29b0e93b2a7570
- [x] T39 · Anclar los chunks al capítulo en el retrieval en español   R1 · route:inline · tree:dae20bec8a5c382fcec9cb2aad3742f993c24c1b
- [x] T40 · Evaluar retrieval más donante con preguntas fijas de español y código   R1 · route:inline · tree:6cc0af898c2729cd665ec913382b0741d83d610e
- [x] T41 · Trocear el código por definiciones completas con su encabezado   R1 · route:inline · tree:39a217468bd9acb26d39daf51821282f058669d5
- [x] T42 · Elegir el tamaño de bloque chunkwise según el lote en el mezclador   R1 · route:inline · tree:bb532a0660c60554fb8d20332359ac257ac0d11d
- [x] T43 · Agregar slots exactos internos al mezclador delta int8   R1 · route:inline · tree:943dea1e5c0ce4e80c8dafa970defc1d494b2304
- [x] T44 · Conectar los slots exactos en los trunks delta de ambos modelos   R1 · route:inline · tree:55ec2e9224f3cf1e6783ecb6142f26c32ae0c93f
- [x] T45 · Medir recuerdo de aguja dentro del contexto en ambos trunks   R1 · route:inline · tree:93cb9b91fd3529d68087730c7f86fa05cb66a2db
- [x] T46 · Aprender la aguja con currículo de 128 a 512 posiciones   R1 · route:inline · tree:e1d8fdd550063e72120228032372054cb865ba01
- [x] T47 · Dar supervisión densa con varias agujas por secuencia   R1 · route:inline · tree:4fd79b8e989c3eb5565088d2d15786ea8c232bdc
- [x] T48 · Verificar que la copia se aprende a 128 posiciones con 3000 pasos   R1 · route:inline · tree:d460f479852a6b3897c5f59b41d8fd5f77743c27
- [x] T49 · Repetir cada consulta de aguja para densificar la señal   R1 · route:inline · tree:1778fedb7d9ac3fe3c75f0e892492e2d83ced71f
- [x] T50 · Medir delta con y sin slots a 128 posiciones con consultas repetidas   R1 · route:inline · tree:2d4bda09cb7f91f2e271cbc8766ed19ba88dd7b0
- [x] T51 · Corregir la admisión de slots a bigramas clave-anterior valor-actual   R1 · route:inline · tree:2a748c02fc0f91b6b05e9435e50fe13ea9a54f18
- [x] T52 · Medir delta con slots bigrama a 3000 pasos en 128 posiciones   R1 · route:inline · tree:b93cc1f20c93995a868ffa8b6aaf47bae3f83f0d
- [x] T53 · Medir admisión y aciertos de slots durante la evaluación de aguja   R1 · route:inline · tree:bf8207461400e2493b883adb30d6d08ccfc33cc2
- [x] T54 · Medir la distribución de similitud máxima de slots en evaluación de aguja   R1 · route:inline · tree:e4178d6d696ae4c6f2474a809a9fba68aea177cc
- [x] T55 · Barrer el umbral de slots en evaluación con bloques de 8   R1 · route:inline · tree:90e21a3bf460673b861fc0e221a50631407c6f7a
- [x] T56 · Medir ocupación de posiciones de aguja en los slots exactos   R1 · route:inline · tree:79cfbee1d50653b04ac4fb1625f2f997ae4c0cf0
- [x] T57 · Medir precisión de selección de slot en consultas con aguja guardada   R1 · route:inline · tree:6a8f1bdf1b6bee63b809877db1ae5336e577ffdc
- [x] T58 · Entrenar lectura suave de slots con bloques de 8 y medir aguja   R1 · route:inline · tree:143b39bfc429b4e3e4ad9fb4980ee8ed6b883982
- [x] T59 · Entrenar lectura suave de slots con bloques de 32   R1 · route:inline · tree:20501fa10b722501ef48ec21ac228f8ec701714b
- [x] T60 · Entrenar lectura suave de slots con bloques de 64   R1 · route:inline · tree:1f580f8f63098184d1635ac1e3d4175f9688c67b
- [x] T61 · Entrenar lectura suave con bloques de 64 en 512 posiciones   R1 · route:inline · tree:30e0e4be5751e4c201d7244a61af5b50499c9863
- [x] T62 · Entrenar lectura suave en 512 posiciones con 64 slots   R1 · route:inline · tree:08a6399063cacc3463de245db58a14da114ea7b4
- [x] T63 · Medir transformer directo en 512 posiciones con 3000 pasos   R1 · route:inline · tree:d48e33fa5150c91b1dd966a7549a68d46e38209e
- [x] T64 · Añadir lectura suave al currículo de aguja 128 a 512   R1 · route:inline · tree:59945261a863d69a8e5090b5d47d271f43e72252
- [x] T65 · Repetir currículo suave con 1000 pasos por etapa   R1 · route:inline · tree:90fed7804ba636d6dbc6799d314dddd291de01af
- [x] T66 · Repetir currículo suave de 1000 pasos con 128 slots   R1 · route:inline · tree:e4e8318cf3be98bdd7bf7945b4a7854d5fb1d86a
- [x] T67 · Repetir currículo suave de 1000 pasos con 256 slots   R1 · route:inline · tree:95c300e3af322379fb460763bf1a952186f90107
- [x] T68 · Extender currículo suave a 1024 posiciones con 256 slots   R1 · route:inline · tree:b9066f44d5a9971f1c5ca486bc2088b4002bc434
- [x] T69 · Repetir currículo a 1024 posiciones con 512 slots   R1 · route:inline · tree:43527e726c397efb8aa0f8134b84910f55cf446f
- [x] T70 · Repetir currículo a 1024 posiciones con 1024 slots   R1 · route:inline · tree:ace2e7b4c218e08a1712da9fad5cd2ef4e73fa51
- [x] T71 · Simular almacenamiento int8 de claves y valores de slot   R1 · route:inline · tree:5913249b0ed7a3cbbc85fd1d5bd15f7aa9e06c66
- [x] T72 · Medir variación entre semillas de la etapa 1024 en fp32 e int8   R1 · route:inline · tree:39e94aa772dc614fc076e5ed91331b292fd8f3ff
- [x] T73 · Agregar helper multi-semilla con media y rango por etapa   R1 · route:inline · tree:fa5b0482f6a64df7423361ba6c33273d4e10a5dc
- [x] T74 · Comparar delta solo contra delta con slots a igual presupuesto de bytes   R1 · route:inline · tree:50157032fbe1ff5df1cf2edbb30fc243c56387b6
- [x] T75 · Repetir la comparación a igual presupuesto con clave dispersa   R1 · route:inline · tree:7b882c5749adc3c7a04484bb121ec62ef608569c
- [x] T76 · Extender la comparación a igual presupuesto a 1024 posiciones   R1 · route:inline · tree:99bc86682b6b36e15b67f44ebbdcf48a5a99d2d2
- [x] T77 · Repetir currículo a 1024 con lr 1e-3 y tres semillas   R1 · route:inline · tree:05f1119f8bc4341c236bb71e78517a9fbe13f05e
- [x] T78 · Reportar exactitudes por semilla en el resumen multi-semilla   R1 · route:inline · tree:30f026c5dc58bd54ad89f5d79512a26e2d094331
- [x] T79 · Identificar la semilla que colapsa en la primera etapa a 1024   R1 · route:inline · tree:23e0c4afd223cdfc42bba059652a5f6abab5c13b
- [x] T80 · Medir curva de pérdida de semillas 42 y 44 en primera etapa   R1 · route:inline · tree:762bb42e7a8b7aec9d175526058e84fbcd5db96d
- [x] T81 · Extender la semilla 44 a 3000 pasos en primera etapa   R1 · route:inline · tree:0b714b361213bc61e8c153dd98a1a1fea78d6f4e
- [x] T82 · Correr currículo a 1024 de semilla 44 con 3000 pasos por etapa   R1 · route:inline · tree:8391e912392e7fcfeae812a740992f53ec8437fc
- [x] T83 · Publicar repo en GitHub y preparar humo de Colab   R1 · route:inline · tree:1ebd276eb219e3b5b7b59d4c2e532d0120385b1f
- [x] T84 · Agregar marcador de paquete tests para imports en Colab   R1 · route:inline · tree:cd2fb0cc412f2e2292983c805bcb441c6ff52b27
- [x] T85 · Saltar tests de corpus real cuando el dato no está en el checkout   R1 · route:inline · tree:b9a0e9b84cbd3c909e996c55b3fc4591f1e7befd
- [x] T86 · Crear piloto de destilación con maestro congelado en Colab   R1 · route:inline · tree:74b5fd223baf6fbe19700182bb01709d73d3f2b3
- [x] T87 · Escalar la inicialización de embeddings del piloto de destilación   R1 · route:inline · tree:ca5969b9eafa5e452d54e5b2dbaf62d7bfa9f24d
- [x] T88 · Reanudar destilación a 2000 pasos y agregar control transformer   R1 · route:inline · tree:b260728d798883cbd10035937d9d84cc0f2375b8
- [x] T89 · Registrar control transformer de destilación en Colab   R1 · route:inline · tree:b53d96e5c932cb75a54c93c1f79834c04291f65b
- [x] T90 · Repetir delta de destilación desde cero con horario único   R1 · route:inline · tree:5bcf76d1c2fc35261531af56c0793bb37115222d

## History
L1 · "Crear un modelo propio que reinvente el paradigma y sea eficiente, barato y no pesado"
