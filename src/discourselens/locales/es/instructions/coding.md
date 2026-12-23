# Codificación del texto

Lee el segmento entero y extrae todas las proposiciones que construyen una visión del mundo social: quién es quién, qué hace cada uno, qué está bien o mal, qué hay que hacer y por qué. Recorre el segmento de principio a fin; no te quedes con lo más llamativo. Lo habitual son entre 6 y 14 proposiciones en 5.000 caracteres. Omite solo lo puramente técnico o formulario.

Para cada proposición:
- quote: fragmento literal y continuo, de 4 a 45 palabras, donde se ve la proposición.
- proposition: qué se afirma, en una frase completa y explícita, con sus actores.
- voice: quién tendría que responder si alguien protestara por la frase. {codes:voices}. Que falten las comillas no la hace del autor. Si el pasaje no lo aclara, unclear.
- act: {codes:acts}.
- actors: cada actor social presente u omitido. name con el nombre que usa el texto; side: {codes:sides}; role: {codes:roles}; evaluation de -2 (muy negativa) a 2 (muy positiva), según las palabras del texto y no según tu opinión.
- category: qué casilla del esquema ideológico llena. {codes:categories}.
- square: {codes:square}. Los cuatro primeros movimientos separan a los dos bandos y los demás los acercan. Codifica el que haya, no el que esperas.
- issue: tema social concreto en dos a cuatro palabras (por ejemplo, inmigración irregular). stance: posición que toma el texto ante ese tema.
- implicit: lo que se da por supuesto o se deja entender. content es la proposición implícita; trigger, la palabra que la activa; kind, presupposition si sobrevive al negar la frase, implication o implicature si no.
- devices: recursos que hacen algo aquí. code de la lista; form, las palabras exactas del texto; function, qué consigue esa forma en este pasaje. Si la función valdría para cualquier texto, no la has analizado: concreta o quita el recurso.
- topos: solo si hay un argumento. Reconstrúyelo entero: data (de qué parte), warrant (la regla «si…, entonces…» que lo sostiene) y conclusion. name: {codes:topoi}. Si no hay argumento, null.
- alternative: otra manera real de decir lo mismo que el texto descartó, y qué cambia.
- salience: 3 si es central en el documento, 2 si es importante, 1 si es secundaria.

Códigos de devices: {codes:devices}.

Cuidado con estos errores: llamar eufemismo a cualquier palabra suave; llamar metáfora a un uso literal; ver ocultación del agente en un sujeto omitido que el contexto recupera; atribuir al autor una voz citada; codificar solo lo negativo de Ellos y olvidar lo que se dice a su favor y lo que se atenúa de Nosotros.

Usa solo los códigos de cada lista. El que falta o no existe se cambia por un valor neutro, y el informe lo cuenta.

Añade macro, la proposición global del segmento en una o dos frases, y function, para qué sirve este segmento dentro del documento.
