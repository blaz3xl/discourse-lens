# Cómo analiza un texto DiscourseLens

Esta guía es para lingüistas. Explica qué teoría sigue el programa, qué ocurre en cada etapa de un estudio, qué comprueba el programa por sí solo y qué solo puede comprobar usted. Versión inglesa: [METHOD.md](METHOD.md). La bibliografía que justifica estas decisiones se revisa en [research/REVISION.es.md](research/REVISION.es.md).

## En un párrafo

Un estudio es una secuencia fija de tareas. La lectura la hace un analista: un modelo de lenguaje que usted conecta o un asistente, como Claude o ChatGPT, a través de [MCP](MCP.es.md). El programa divide el texto, plantea cada tarea, comprueba que las citas estén en el texto, calcula todas las tablas y guarda los resultados. Usted decide la pregunta y el contexto, revisa los pasajes codificados y responde de las conclusiones.

## La teoría y sus razones

### Van Dijk: discurso, cognición y sociedad

El marco es el enfoque sociocognitivo de Teun A. van Dijk. El discurso y la sociedad no se relacionan de forma directa, sino a través de lo que las personas saben y creen. El programa mantiene separadas tres cosas:

- **Ideología**: creencias básicas que comparte un grupo.
- **Actitud**: la opinión del grupo sobre un asunto concreto, como la inmigración o los impuestos.
- **Lo que dice el texto**: proposiciones, cada una ligada a un pasaje.

El estudio construye primero un **modelo de contexto**: género, fecha, lugar, ocasión, acción que realiza el texto, quién habla y con qué papel, a quién, con qué metas y qué conocimiento da por sabido. Cada dato lleva su origen: lo dice el texto, lo aportó usted, lo dice una fuente o es conocimiento general del analista, sin verificar. Lo que no se puede saber queda anotado como desconocido.

### El poder se establece fuera del texto

La dominación es una relación entre grupos, no un rasgo de las palabras. Un texto duro contra quien manda y otro contra quien no puede responder se parecen en la forma y hacen cosas opuestas. Por eso el modelo de contexto lleva, antes de codificar, un bloque sobre el poder:

- qué poder tiene quien habla y a cuánta gente llega;
- cada grupo: si tiene menos, igual o más poder que quien habla, aquí y ahora, y si puede responder en el mismo sitio;
- qué derecho, recurso o interés está en juego, y qué norma lo protege;
- la **orientación** del texto: sostiene una dominación, la resiste, apoya a quienes la resisten, pide cuentas a un poder, es una disputa entre iguales o no se puede saber.

Lo que el texto dice sobre quién manda es lo que representa, no una prueba: el programa no acepta que la relación de poder se apoye solo en él. Sin una relación conocida, la orientación queda en «no se puede saber». Si solo se apoya en el conocimiento general del analista, el informe la da como provisional. **Este bloque es el que más conviene que complete usted** en las notas de contexto, con datos y fuentes.

La codificación recibe quién tiene poder sobre quién, pero no la orientación, para que no condicione la lectura.

La reconstrucción ideológica usa el esquema de seis casillas de van Dijk (identidad, actividades, metas, normas y valores, relaciones entre grupos, recursos) y el **cuadrado ideológico**: destacar lo bueno de Nosotros y lo malo de Ellos, atenuar lo malo de Nosotros y lo bueno de Ellos. A esos cuatro movimientos se añaden los contrarios (autocrítica, modestia, reconocimiento y disculpa del otro), porque los textos de resistencia y de solidaridad los usan. Ninguna casilla es obligatoria: el programa solo pide que se expliquen las que el propio texto repite en tres proposiciones o más. El populismo, el autoritarismo y la polarización no se admiten como nombres de ideologías: se anotan aparte, como estrategias, formas de ejercer el poder o recursos.

Las ideologías son pocas, generales y de un grupo, y un solo texto rara vez prueba una. Por eso el analista dice qué grupo la comparte, qué actitudes de este texto la apoyan y qué se sabe de ese grupo fuera de él. Si no consta nada, el informe lo dice: es una lectura de este texto. También puede concluir que con este texto no se puede establecer ninguna, y por qué. Es un resultado, no un defecto.

**Separar a Nosotros de Ellos no es lo mismo que dominar.** Un manifiesto antirracista y un editorial contra la inmigración pueden polarizar igual. Lo que los distingue es quién tiene poder sobre quién. Por eso cada actitud y cada argumento dicen si sostienen una dominación o la resisten, y solo cuando la relación de poder se conoce.

### De la etiqueta a la explicación

Decir que un texto usa una metáfora no es analizarlo. Van Dijk pide tres cosas de cada forma, y aquí cada hallazgo tiene que darlas:

1. **Con qué otras formas trabaja.** Ha de citar otro pasaje, donde está la otra forma.
2. **Qué invita a imaginar, a dar por sabido o a opinar.** Es lo que el texto propone. Si los lectores lo aceptan no se puede saber leyendo el texto.
3. **Qué hace en la sociedad**: qué grupo gana o pierde, en qué conflicto, y si eso sostiene una dominación, la resiste o ninguna de las dos cosas. Ha de nombrar a un actor del estudio o decir que no se puede establecer.

Además, cada hallazgo anota lo que da por sabido y si es sabido de todos, solo de un grupo, discutido, falso o nuevo. De lo discutido y de lo falso hay que decir quién lo discute y con qué fuente.

El programa comprueba que las tres estén, que el pasaje exista y que el grupo tenga nombre. No puede comprobar que la explicación sea buena. El examen crítico, el ensayo y el informe reciben los tres pasos.

En `tests/examples/` hay dos textos inventados: un editorial que sostiene una dominación y una hoja de protesta que la resiste. Los textos y sus análisis completos se hicieron con Claude. Sirven de ejemplo y de prueba del programa, no de validación. Los dos separan a Nosotros de Ellos de la misma manera. Lo que los distingue es quién tiene poder sobre quién.

### Manipular es un juicio

La manipulación no es un recurso del lenguaje: las mismas formas sirven para persuadir con honradez. Van Dijk la define por la situación. Por eso el ensayo solo puede usar la palabra si responde a cuatro preguntas con pasajes: qué poder o acceso usa quien habla, por qué quienes lo reciben no pueden resistirse, a quién beneficia y a quién perjudica, y en qué hecho concreto ocurre. Ha de decir también qué necesitaría saber un lector para resistirse. Las respuestas se imprimen en el informe. Si faltan, el texto se devuelve.

### Argumentación práctica

Los textos políticos argumentan a favor de hacer algo. De tres a seis argumentos principales, el analista anota la conclusión, las circunstancias, la meta, el valor, los medios, la garantía y la premisa más débil. Sigue el esquema de premisas de Fairclough y Fairclough. Sus preguntas críticas no se aplican una por una: la premisa más débil hace ese papel.

### Actores sociales

Cada proposición registra sus actores: el nombre que usa el texto, el lado (Nosotros, Ellos, terceros, sin asignar), el papel y la evaluación de −2 a 2. También se codifican recursos como la descripción de actores, la categorización, la omisión del agente y la nominalización. El analizador sintáctico añade la parte gramatical: cuántas veces cada actor actúa o recibe la acción. Se inspira en el trabajo de van Leeuwen sobre los actores sociales, pero **no** es su red completa de categorías. Tampoco se codifican sus cuatro tipos de legitimación; la legitimación y la deslegitimación solo se marcan como recursos.

### Topoi con su garantía

Un topos es una regla general que permite pasar de un dato a una conclusión. Aquí no basta con la etiqueta. Hacen falta el dato, la garantía (la regla «si…, entonces…») y la conclusión. Si falta uno, el programa elimina el topos. La lista de nombres es cerrada (peligro, carga, ley, historia y otros).

## Las etapas de un estudio

| Etapa | Qué hace el analista | Qué comprueba el programa |
|---|---|---|
| 1. Contexto | Construye el modelo de contexto, con la relación de poder, a partir de la lista de documentos, sus notas y el comienzo del texto | Que la relación de poder esté, o que se diga que no se conoce, y que no se apoye solo en el texto |
| 2. Codificación | Codifica cada segmento: cita literal, proposición, voz, acto de habla, actores, casilla del esquema, casilla del cuadrado, tema, sentido implícito, recursos, topos, formulación alternativa y relevancia | Citas, recursos, topoi y tramos sin codificar |
| 3. Segunda codificación | Vuelve a codificar un segmento de cada cinco (no en los estudios por MCP) | Compara las dos codificaciones |
| 4. Actores y temas | Agrupa los nombres de un mismo actor o tema y escribe búsquedas para cada actor | Que las búsquedas sean válidas |
| 5. Hallazgos | Resume el texto en una idea y dice cómo se llega a ella: qué se omite, qué se generaliza y qué se integra. Formula de 8 a 12 tesis (menos en un texto corto) sobre cómo construye el texto su versión de la realidad y explica cada una en tres pasos | Que el resumen no se salte ningún segmento; al menos cinco hallazgos de tres niveles (menos en un texto corto), con dos pasajes cada uno, los tres pasos, una alternativa y una lectura rival |
| 6. Ideología | Esquema, cuadrado, actitudes, ideologías, sus relaciones y los argumentos | Que se expliquen las casillas que el texto repite; que cada ideología tenga grupo, actitudes y una ideología rival, o que se diga por qué no hay ninguna; una ideología «central» necesita cuatro pasajes de al menos dos tercios del texto |
| 7. Silencios y sorpresas | Propone lo que falta y cabía esperar, con las búsquedas que lo encontrarían | Ejecuta esas búsquedas en los documentos |
| 8. Examen crítico | Intenta demostrar que cada hallazgo, actitud, casilla del cuadrado, argumento, ideología, relación y silencio está mal: mantener, revisar o descartar. Lo descartado no llega al ensayo | Que todos los elementos tengan veredicto |
| 9. Informe | Redacta cinco secciones: contexto y tesis; actores y agencia; estrategias y argumentación; configuración ideológica; silencios, contraevidencia y conclusión | Identificadores citados, extensión, número de citas, cifras, fórmulas vacías, exceso de atenuaciones, recursos nombrados sin explicación, citas amontonadas y la palabra «manipular» sin sus cuatro respuestas |
| 10. Hipótesis | Solo si la dio: la confronta con el análisis terminado | Identificadores citados |

Los controles de calidad son reglas fijas. Cuando una respuesta no los cumple, se devuelve una vez con los motivos. La segunda se acepta, y los defectos que quedan constan en el informe. Estas reglas detectan vicios de un mal análisis. No juzgan si un análisis es bueno.

Conviene saber además:

- Los **segmentos** tienen unos 5000 caracteres y se cortan entre párrafos u oraciones. Por defecto se leen como máximo 80. De un corpus mayor se toma una muestra a intervalos regulares, y el informe dice cuánto se ha leído.
- **Cuánto se pide** depende de la longitud. Desde 40 proposiciones codificadas se pide todo: de 8 a 12 hallazgos, hasta 8 silencios, hasta 6 argumentos y el informe entero. Con menos se pide la parte proporcional, y nunca menos de la cuarta parte. Los controles bajan en la misma medida. Esas cifras son un criterio nuestro, no una medida.
- **Un texto puede no tener ideología.** Una receta o un horario terminan sin ella y sin defectos si el analista explica por qué. Lo mismo vale para un texto con actitudes que no bastan para probar ninguna.
- **Partes sin leer.** Si un segmento falla varias veces, el estudio sigue sin él. El informe dice cuál es y por qué no se leyó: el modelo se negó, la respuesta no servía o no se pudo hablar con el proveedor. Los modelos pueden negarse a leer insultos o amenazas, así que un hueco de este tipo importa más que los otros.
- **Codificar sin nombres** (opcional, desactivado al principio). Al codificar y al agrupar actores no se da el nombre del documento, ni el de quien habla, ni los datos del contexto que lo repiten. La pregunta de investigación también se retira si lo nombra. Desde los hallazgos se vuelve a dar todo. El texto no se toca: si él mismo dice quién habla, el analista lo lee. No existe en los estudios por MCP, porque el asistente ya ha leído el contexto.
- El **examen crítico** lo hace el mismo modelo, o el mismo asistente, que escribió el análisis. Es una segunda mirada, no un juez independiente. En un estudio por MCP ocurre en la misma conversación.
- **Silencios**: el programa cuenta las apariciones de cada búsqueda propuesta y se las muestra al examinador. No elimina por sí solo ningún silencio. Mire esas cifras antes de repetir que algo falta.
- **Comparación**: sin documentos de comparación, las palabras clave se miden frente a listas de frecuencia generales. Lo que se afirme como distintivo o ausente queda entonces peor fundado.

## Cómo se verifica una cita

Para cada proposición codificada, el programa busca la cita dentro de su segmento.

- Compara solo letras y cifras. No cuentan las mayúsculas, los espacios, la puntuación ni los saltos de línea. Las palabras sí: una palabra cambiada, añadida u omitida hace fallar la cita.
- La coincidencia debe empezar y terminar en límite de palabra y tener al menos seis letras o cifras.
- Lo que se guarda y se muestra es el texto del documento, no la copia del analista.
- Una cita que no aparece se devuelve una vez para que se corrija. Si vuelve a fallar, se descarta y se cuenta en el informe.
- Un recurso cuya forma exacta no está en el segmento se descarta. Si lo que no está es la palabra que activaría un sentido implícito, se quita la palabra y se conserva el sentido. El programa cuenta los dos casos.
- Un código que falta o no está en la lista se cambia por un valor neutro, y el informe dice cuántos fueron. Una voz sin indicar queda como «no queda claro», nunca como la del autor, y no entra en los recuentos de la voz propia.
- Si un tercio o más de un segmento largo queda sin ninguna proposición, se pide una vez que se lea ese tramo.

En el informe, cada referencia como [P3.7] remite al pasaje literal con su página o párrafo. P3.7 es la séptima proposición guardada del segmento 3.

**Lo que esto no demuestra.** Que las palabras están en el texto no implica que la paráfrasis sea fiel, que el sentido implícito exista, que la voz esté bien atribuida (la del autor o una citada) ni que la interpretación se sostenga. Eso le toca comprobarlo a usted.

## Cómo se oculta la hipótesis

La hipótesis que usted escribe no aparece en ninguna tarea hasta que el análisis y el informe están redactados. Solo entonces se confronta con ellos, con uno de cuatro veredictos: se sostiene, se sostiene en parte, el análisis la contradice o no puede decidirse con este texto.

Esto protege las tareas del programa, no su conversación. Si le cuenta la hipótesis al asistente en el chat, o le pide que cree el estudio con ella, el asistente ya la ha visto. Para una lectura ciega, cree el estudio en el Estudio web y deje que trabaje en él un asistente en una conversación nueva, o no enuncie la hipótesis hasta el final. La pregunta de investigación, a diferencia de la hipótesis, sí se muestra durante la codificación.

## La segunda codificación

Cuando el estudio lo ejecuta un modelo conectado, uno de cada cinco segmentos (al menos dos, en estudios de tres segmentos o más) se codifica otra vez desde cero. El programa empareja las proposiciones de ambas codificaciones que se solapan en el texto y ofrece:

- **detección**: cuántas proposiciones encontraron las dos;
- para la voz, el acto de habla, la casilla del esquema, la del cuadrado y el topos: porcentaje de acuerdo, alfa de Krippendorff y AC1 de Gwet;
- lo mismo para el lado y la evaluación de los actores que las dos nombran igual. En la evaluación, el alfa tiene en cuenta el orden (de 1 a 2 hay menos desacuerdo que de −2 a 2) y no se da el AC1;
- para los actores, los recursos y los sentidos implícitos, que pueden ser varios en cada proposición: la parte en común, es decir, lo que señalaron las dos codificaciones de todo lo que señaló alguna. Los sentidos implícitos se comparan por las palabras que los activan.

Cada fila dice cuántos casos compara. Con menos de cinco no se calcula.

Mide si el mismo método da dos veces el mismo resultado. **No** mide si la codificación es correcta: un modelo puede repetir un error con gran constancia. Tampoco es fiabilidad entre codificadores humanos. Para eso, codifique usted una muestra, sin ver la del programa, y compare.

En los estudios por MCP no hay segunda codificación, porque el asistente vería la primera. La comparación usa la codificación original, así que sus correcciones no cambian las cifras. Lo que se corrigió con versiones anteriores no conservó la original.

## Qué son y qué no son las estadísticas

Todas las cifras las calcula el programa, nunca el modelo. El informe se coteja con ellas: se señala cualquier número de dos o más caracteres que no aparezca en una tabla, una cita, el modelo de contexto o sus notas.

No confunda dos clases de cifras:

1. **Recuentos de la codificación** (actores, evaluaciones, recursos, topoi, voces, contraste entre Nosotros y Ellos). La aritmética es exacta. Las etiquetas en que se basa son juicios de un modelo. Revíselas antes de citar las cifras.
2. **Recuentos del texto** (frecuencias, palabras clave, colocaciones, concordancias, gramática). No dependen del modelo. Sí dependen del analizador, de las listas y de la calidad del texto extraído.

Una cifra es un motivo para leer, no un hallazgo. En particular:

- Las pruebas de significación suponen observaciones independientes. Las palabras de un texto no lo son. Por eso las pruebas entre grupos usan un valor por texto, y las diferencias entre textos sueltos se describen sin prueba.
- Con pocos textos ninguna diferencia puede salir firme, por grande que sea: con tres textos frente a tres, la p no baja de 0,10. El programa lo dice cuando ocurre.
- Los textos de un mismo autor, de una misma procedencia o de fechas cercanas se parecen entre sí, y entonces las cifras parecen más firmes de lo que son. El programa avisa cuando los grupos van uno detrás de otro en el tiempo y, en «Rasgos y resultado», cuando hay textos que comparten autor o procedencia.
- Una palabra clave que está en menos de tres textos puede ser cosa de un texto y no del conjunto. La tabla la señala.
- Con un solo texto las cifras son descriptivas. No dicen nada sobre un discurso ni sobre una población.
- El tamaño del efecto (Log Ratio) dice cuánto difieren dos frecuencias. G² solo dice cuánto indicio hay de que no sea azar.
- Las fórmulas de legibilidad cuentan la longitud de palabras y frases. No dicen nada de ideología ni de comprensión.
- Las marcas gramaticales de evaluación, metáfora, topos, mitigación y cláusulas de descargo son candidatas que hay que leer, no hallazgos.
- Las odds ratio, los puntos de corte y las curvas de supervivencia describen asociaciones en sus textos. El resultado tiene que haberse juzgado con independencia de los rasgos. En «Rasgos y resultado», los textos de menos de 100 palabras quedan fuera si no lo cambia, y la p se ajusta al número de rasgos.
- «Primera aparición» cuenta todos los textos, también los que acaban sin mencionarlo. El log-rank y la hazard ratio comparan otra cosa: el ritmo entre los textos que aún no han terminado.
- Los textos sacados por sorteo permiten decir cuán común es algo. Los típicos, los raros o los de más puntos, no. «Elegir textos para leer» los saca con una regla escrita.

En el programa, cada medida va con su nombre, su fórmula, su lectura, una cautela y una fuente.

## El cribado y los marcadores

Analizar bien un texto lleva tiempo. Con muchos textos conviene saber por cuáles empezar. El programa ofrece dos ayudas, inspiradas en la nutrición clínica: un cuestionario breve, como el que se usa para detectar riesgo de desnutrición, y unas medidas que se calculan solas, como una analítica.

### Trece preguntas

Once suman puntos. Cada una se responde con 0, 1 o 2, o con «no aplicable»: grupos con etiquetas, Nosotros y Ellos, rasgos negativos de un grupo, deshumanización, responsables visibles y ocultos, actos frente a carácter, valoración presentada como información, voces que faltan, culpa, amenaza y lo que se da por hecho. El máximo es 22. Las otras dos están a prueba y no suman: negar que haya discriminación, y elogiar o proteger a un grupo decidiendo por él. Puede responder usted, un modelo conectado o un asistente por MCP.

- **Cada punto lleva su prueba.** Hace falta una cita literal, que el programa busca en el texto. En «voces que faltan» basta una nota, porque la prueba es una ausencia.
- **Cada respuesta con puntos dice contra quién, por qué motivo y quién lo hace.** Contra quién: el grupo que sale peor parado, con las palabras del texto, o nadie en concreto. El motivo es la forma de dominación, de una lista cerrada: racismo y xenofobia, sexismo, clase social, religión, sexualidad e identidad de género, discapacidad y salud, edad, nación y lengua, ideas políticas, o ninguna concreta. La segunda forma es solo para los ataques que unen dos. Quién lo hace: el autor, alguien a quien cita y acepta, o alguien a quien cita para rechazarlo.
- **Lo que un texto cita para rechazarlo no suma.** Se cuenta aparte, como «denuncia».
- **El poder de cada grupo se juzga una vez por texto.** Menos, parecido, más o no se sabe, solo en aquello por lo que se le ataca, y con un motivo, un lugar y una época. Lo que el texto dice de un grupo no sirve como prueba de su poder.
- **Se puede responder sin saber de quién es.** Una casilla oculta el autor, la procedencia y el nombre del texto, y el cribado lo anota.
- **El acuerdo se mide.** Si dos personas criban los mismos textos, el programa calcula el alfa de Krippendorff de cada pregunta. Las respuestas de un modelo que usted corrige no cuentan, porque ya no son de ninguno de los dos.

### El termómetro crítico del discurso

Es el nombre del dibujo con el que se ve el resultado: el total y, siempre, su margen de error. Un total alto quiere decir que conviene leer ese texto a fondo. Un cero quiere decir que con estas preguntas no se ha encontrado nada. No dice que un texto sea racista, manipulador o ideológico. Con menos de ocho preguntas aplicables no se compara.

- **El perfil.** Cada forma de dominación aparece aislada (una pregunta con 1 punto), repetida (dos preguntas, o una con 2 puntos) u organizando el texto (al menos dos preguntas con 2 puntos), con los pasajes que la sostienen. Se agrupan según el ataque vaya contra grupos con menos poder, parecido o más. Las formas no se suman, no se restan y no se ordenan por importancia. De casi todas las formas presentes se muestran dos cosas que mirar en el análisis completo.
- **El margen de error.** Dos evaluadores no dan siempre el mismo total al mismo texto. El programa mide cuánto se separan los suyos cuando comparten al menos 30 textos. Hasta entonces usa las cifras de nuestro estudio, y lo dice.
- **La comparación.** Puede poner varios cribados terminados uno junto a otro. Si los separan menos puntos que la diferencia mínima, el programa dice «no se muestra una diferencia». También avisa si cambian la lengua, el género, la extensión o el evaluador.
- **El corte.** No hay uno general. Cuando haya analizado a fondo al menos diez textos que lo merecían y diez que no, el programa busca en los suyos (en «¿Funciona?») el corte más alto que encuentra al menos 90 de cada 100 que lo merecían. Luego corrige la cifra, porque un corte siempre parece mejor en los textos con los que se eligió. Si usted escribe cuántos de cada 100 textos como los suyos cree que lo merecen, le dice cuántos leería y cuántos se le escaparían. Ese corte vale para su tipo de textos.
- **Los cribados anteriores.** El primer cuestionario tenía doce preguntas y 24 puntos. Sus cribados se abren igual y conservan su total, pero no se comparan con los nuevos.

### Diez marcadores

Son proporciones que cualquiera puede recontar: tantos casos de tantas ocasiones. Cada una lleva su intervalo de confianza y ejemplos con su lugar en el texto. Con menos de diez ocasiones no se valora. Si elige textos de comparación, verá si el valor es habitual entre ellos: hacen falta 20, y con 120 es más sólido. Por defecto no se cuentan las citas de cinco palabras o más, que son de otra persona.

### Qué se ha comprobado

Los marcadores se probaron con dos corpus públicos en inglés etiquetados por personas: 1193 noticias juzgadas partidistas o no (SemEval-2019, tarea 4) y 351 artículos con los fragmentos de propaganda marcados (SemEval-2020, tarea 11). El AUC es la probabilidad de que un texto partidista tenga un valor más alto que uno que no lo es; 0,5 es el azar. La última columna dice cuántas veces más aparece el marcador dentro de la propaganda anotada que en el conjunto del texto.

| Marcador | AUC en 600 noticias de medios nuevos (IC 95 %) | Dentro de la propaganda anotada (IC 95 %) |
|---|---|---|
| Palabras cargadas | 0,71 (0,67-0,75) | 1,7 (1,6-1,9) |
| Grupos con adjetivo | 0,66 (0,59-0,73) | 1,5 (1,3-1,7) |
| Certeza sin fuente | 0,64 (0,56-0,72) | 1,4 (1,2-1,7) |
| Oraciones con nosotros o ellos | 0,63 (0,58-0,68) | 1,2 (1,1-1,3) |
| Grupos nombrados en bloque | 0,57 (0,46-0,68) | 1,1 (0,9-1,2) |
| Imágenes deshumanizadoras | 0,54 (0,45-0,63) | 1,9 (1,2-2,5) |
| Acciones convertidas en nombre | 0,53 (0,49-0,58) | 1,1 (1,0-1,2) |
| Acciones sin responsable | 0,42 (0,37-0,48) | 1,0 (0,9-1,1) |
| Actores con nombre o cargo | 0,42 (0,37-0,47) | 0,7 (0,6-0,7) |
| Valoraciones negativas junto a grupos | 0,34 (0,17-0,52), solo 49 textos | 2,0 (1,7-2,2) |

Tres lecciones:

1. **Omitir al responsable no delata a un texto.** Ese marcador y el de las acciones convertidas en nombre siguen sobre todo el género. Sirven para comparar cómo trata un mismo texto a unos actores y a otros.
2. **La longitud engaña.** En ese corpus los textos partidistas son más largos, y la longitud sola alcanza un AUC de 0,72. Compare textos de extensión parecida.
3. **Las preguntas distinguen mejor que los marcadores.** En 60 de esas noticias, emparejadas por longitud, la puntuación del cribado alcanzó un AUC de 0,86 (0,76-0,96), y las palabras cargadas 0,71.

Esas 60 noticias las cribaron dos modelos de lenguaje con el primer cuestionario, sin saber de dónde venían ni qué etiqueta tenían. Las preguntas menos fiables fueron «voces que faltan» (alfa 0,45) y «poder de quien habla» (0,37). La segunda ya no suma: el poder se juzga ahora aparte, para cada grupo. Sin ella el resultado no cambia (AUC 0,87).

Los mismos modelos cribaron 48 textos en español (discursos políticos, noticias y artículos de enciclopedia). La puntuación separó los discursos del resto (AUC 0,94; 0,84-1,00; sin «poder de quien habla», 0,90). Es un contraste fácil, porque también cambia el género. «Voces que faltan» no fue fiable en español (alfa 0,06): tome ese punto como una nota, no como una medida.

| Acuerdo entre los dos modelos | Inglés, 59 textos | Español, 48 textos |
|---|---|---|
| Correlación intraclase del total (IC 95 %) | 0,88 (0,77-0,94) | 0,89 (0,80-0,94) |
| Alfa de las preguntas, media (extremos) | 0,64 (0,37-0,85) | 0,62 (0,06-0,81) |
| Total de 24 puntos: límites de acuerdo | −4,5 a 4,8 | −2,6 a 4,6 |
| Total de 24 puntos: error de medida (SEM) | 1,68 | 1,29 |
| Total de 24 puntos: diferencia mínima (IC 95 %) | 4,67 (3,3-6,0) | 3,57 (2,4-4,8) |
| Total de 22 puntos: límites de acuerdo | −4,2 a 4,9 | −2,3 a 4,2 |
| Total de 22 puntos: error de medida (SEM) | 1,64 | 1,17 |
| Total de 22 puntos: diferencia mínima (IC 95 %) | 4,55 (3,1-6,1) | 3,25 (2,2-4,3) |

La diferencia mínima son los puntos que deben separar a dos textos para decir que difieren, con un evaluador cada uno. El total de 22 puntos se ha calculado con las mismas respuestas, sin la pregunta que ya no suma. El programa redondea hacia arriba y pide 5 puntos, o 7 si los dos textos llegan a 10, porque con totales altos los modelos se separaron más. Usa las cifras de los textos en inglés para todas las lenguas: son las mayores.

Con el total de 22, el corte que encuentra al menos 90 de cada 100 noticias partidistas está en 4 puntos, y descarta 57 de cada 100 de las demás. Es un ejemplo, no una norma.

**Estas cifras son de dos modelos de lenguaje, no de personas.** Además, el grupo, la forma de dominación, quién lo hace, el poder y las dos preguntas a prueba no estaban en aquel cuestionario. Todavía no se sabe cuánto coinciden dos evaluadores al responderlos.

**Lo que falta.** Que un texto sea partidista no equivale a que merezca un análisis crítico. Nadie ha comparado todavía el cribado con el juicio de analistas del discurso, ni ha medido el acuerdo entre personas. Los modelos podrían además haber visto esos corpus públicos durante su entrenamiento. Hasta que se haga esa validación, use la puntuación para ordenar la lectura, no para concluir.

## Revisar y corregir

Revise antes de citar. Como mínimo, todos los pasajes citados en el informe.

- **Cada proposición** se puede aceptar, corregir o rechazar, con una nota. Puede cambiar las etiquetas y la paráfrasis, y añadir o quitar actores, recursos, sentidos implícitos y el topos. La cita no cambia, y las palabras que usted atribuya al texto pasan la misma comprobación que las del analista. La codificación original se conserva al lado, y el informe dice qué campos se corrigieron. Las rechazadas salen de las tablas y de todas las tareas posteriores.
- **Las contradicciones del cuadrado.** El programa compara la casilla del cuadrado con el lado y la evaluación de los actores. Si una proposición «destaca lo bueno de Nosotros» y ningún actor de Nosotros tiene una evaluación positiva, la señala para que usted la relea. No la cambia, ni dice cuál de los dos códigos está mal. Deja de señalarla cuando usted la revisa.
- **Lo ya redactado no cambia solo.** Tras una corrección, descarte la etapa que quiera rehacer (de actores y temas en adelante, o una sección del informe). Se rehacen esa etapa y las siguientes. El contexto y la codificación no se pueden reabrir así: para eso, cree un estudio nuevo.
- **El informe** imprime el contexto usado, con el origen de cada dato. Recoge las interpretaciones descartadas, con su objeción, y los defectos que quedaron en cada etapa.
- **Quién leyó y quién revisó.** El informe dice qué modelo leyó el texto, de qué proveedor, con qué ajustes, cuándo y en cuántas peticiones. Si leyó un asistente, pone el modelo que él declaró: el programa no puede comprobarlo. Las revisiones hechas en la página van aparte de las que anotó un asistente. En los estudios anteriores a este registro, el informe dice que no consta.
- **Exportación** a Markdown, HTML, DOCX o PDF.

Por MCP, pida al asistente que registre su decisión (herramienta `review_proposition`). El informe la contará como anotada por él, porque el programa no sabe quién la tomó. Las etapas se reabren en el Estudio web.

## Editar las instrucciones

El analista trabaja con once textos: papel, contexto, codificación, actores y temas, hallazgos, ideología, silencios, examen crítico, redacción, hipótesis y cribado. Puede editar cada uno, por idioma, y recuperar el original. Los cambios se guardan en su espacio de trabajo y afectan a las tareas pendientes. El informe reproduce en un anexo las instrucciones modificadas que siguió el análisis.

La forma de las respuestas, las listas cerradas de códigos y los controles automáticos no se pueden editar desde el programa. Una instrucción modificada puede pedir más de lo que los controles admiten, así que pruebe el cambio con un texto corto. Los originales están en `src/discourselens/locales/<idioma>/instructions/`.

## Límites conocidos

**Lenguas.** La interfaz, las instrucciones y los informes existen en español e inglés. El análisis del texto depende de la lengua:

| Lengua | Analizador en la imagen web estándar | Listas de formas discursivas |
|---|---|---|
| Español, inglés | sí | sí |
| Catalán, portugués, francés, alemán | sí | sí, sin revisar por hablantes nativos |
| Italiano | opcional, se instala aparte (licencia no comercial) | sí, sin revisar por hablantes nativos |
| Neerlandés, sueco | no incluido; se puede instalar | no |

Sin listas de formas no se localizan la modalidad, la presuposición, la evidencialidad y marcas semejantes, y las cifras gramaticales quedan incompletas. Sin analizador solo hay formas y oraciones: ni lemas, ni perfiles de palabra, ni papeles de los actores. Aquí no se ofrecen cifras de acierto de estos analizadores en su género textual. Los analizadores se equivocan, sobre todo con textos antiguos, habla transcrita y maquetaciones poco comunes.

**Las categorías las codifica un modelo que ningún estudio ha validado.** No conocemos ninguna validación de la codificación automática de topoi, de este esquema en su conjunto ni de este tipo de análisis crítico en español. Los trabajos publicados hallan que los modelos aciertan más en la estructura general que en casos finos como el eufemismo. Trate cada etiqueta como una propuesta.

**PDF.** El programa lee la capa de texto. Las columnas, las notas al pie, las tablas, los recuadros y las cabeceras pueden quedar desordenados o mezclados con las frases. Las páginas escaneadas necesitan reconocimiento óptico (OCR), que hay que instalar y pedir. Lea el documento dentro del programa antes de analizarlo.

**Lo que no se analiza.** Imágenes, tipografía, composición, sonido, producción y recepción. De un análisis textual no se sigue nada sobre los efectos en los lectores.

**Privacidad.** Con un modelo conectado o un asistente, el texto sale de su equipo y llega a ese proveedor. No los use con material que no pueda compartir.

## Cómo describir el método en un artículo

Diga qué se hizo, quién lo hizo y con qué. Saque los datos del apartado «Método y alcance» del informe y de sus notas. Un modelo que puede adaptar:

> Analizamos [corpus: documentos, fechas, extensión] con DiscourseLens [versión o revisión del código], desde un enfoque sociocognitivo (van Dijk) con reconstrucción de argumentos prácticos y topoi. [Cómo se eligieron los textos: la frase que da «Elegir textos para leer».] El texto se dividió en [n] segmentos, de los que se codificaron [n] ([porcentaje]). La codificación y la síntesis las realizó [modelo o asistente, versión exacta, fechas] con las instrucciones del programa [sin cambios / modificadas así]. El programa verificó que cada cita figura en la fuente. [Los autores] revisamos [n] proposiciones: [n] aceptadas, [n] corregidas y [n] rechazadas. [Una segunda codificación automática de n segmentos coincidió en el x % de las proposiciones; indica estabilidad, no validez.] [Una persona codificó sin ver la anterior una muestra de n segmentos; el acuerdo fue α = x.] La hipótesis [se ocultó hasta terminar el análisis / no se ocultó]. Las frecuencias y palabras clave se calcularon con [medida, referencia, umbrales].

Además:

- Publique o deposite las instrucciones, la pregunta, las notas de contexto y las proposiciones codificadas, si los derechos lo permiten.
- Informe de lo que no ha analizado y de las lecturas rivales que ha considerado.
- No presente la constancia del modelo como fiabilidad, ni la comprobación automática de las citas como comprobación del análisis.
- Siga la política de su revista sobre la declaración del uso de modelos de lenguaje.
