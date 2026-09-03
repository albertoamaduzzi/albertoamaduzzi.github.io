---
layout: archive
title: "CV"
permalink: /cv/
author_profile: true
redirect_from:
  - /resume
---

{% include base_path %}

**Contact:** [alberto.amaduzzi3@unibo.it](mailto:alberto.amaduzzi3@unibo.it)

<iframe src="{{ '/files/CV_Alberto_Amaduzzi_29_08_2026.pdf' | relative_url }}" title="CV Alberto Amaduzzi" style="width:100%; height:85vh; border:none;">
  Il tuo browser non supporta la visualizzazione del PDF incorporato.
  <a href="{{ '/files/CV_Alberto_Amaduzzi_29_08_2026.pdf' | relative_url }}">Apri il PDF in una nuova scheda</a>.
</iframe>

{% comment %}
Versione testuale del CV, mantenuta come sorgente/backup ma non mostrata sulla pagina
(la pagina ora mostra direttamente il PDF sopra). Per tornare alla versione in markdown,
togli i due tag di commento che racchiudono questo blocco.

About
======
As a Physicist, I specialize in complex systems, statistical physics, and data-driven modeling, alongside practical
experience in quantum computing, HPC, and agent-based models. My strong foundation in physics gives me a
deep intuition for underlying AI algorithms and architectures. I am looking for a curious, international
environment that values rigorous problem-solving, where I can push the state of the art and collaborate to
build transformative products.

Education
======
* **PhD in Physics**, Università di Bologna, Nov 2021 &ndash; Mar 2026
  * Statistical mechanics of human mobility. Data analysis and data-informed modelling for human mobility systems.
  * EQF level 8
* **High Performance and Quantum Computing**, Università di Bologna, Jan 2026 &ndash; Current
  * High performance computing, from parallel to accelerated computing, including quantum computation and artificial intelligence methods.
  * EQF level 7
* **Laurea Magistrale in Physics**, Università di Bologna, Oct 2018 &ndash; Sep 2021
  * Theoretical physics: quantum field theory, statistical mechanics, complex systems, standard model, group theory, mathematical methods for physics, general relativity, theory of information, quantum information.
  * EQF level 7
* **Laurea Triennale in Fisica**, Università di Bologna, Sep 2015 &ndash; Oct 2018
  * Basic physics and mathematics courses.
  * EQF level 6

Work experience
======
* **Physicist**, Fondazione Bruno Kessler &mdash; Trento, Italy, Dec 2024 &ndash; Dec 2025
  * Hotspot analysis and risk minimization for the overtourism problem, using origin-destination data.

Projects
======
* **CaLIGOLA**, Oct 2023 &ndash; Apr 2024
  * Visiting period at UC Berkeley.

Skills
======
* Physics and computational physics
* Data analysis and use of mathematical tools and equipment
* Programming: Python, C++, CUDA, bash
* Assisting students in their learning

Language skills
======
* Italian (mother tongue)
* English &ndash; C1 (listening, reading, spoken production, spoken interaction, writing)

Publications
======
  <ul>{% for post in site.publications reversed %}
    {% include archive-single-cv.html %}
  {% endfor %}</ul>

Talks
======
  <ul>{% for post in site.talks reversed %}
    {% include archive-single-talk-cv.html  %}
  {% endfor %}</ul>

Conferences & seminars
======
* Sep 2025 &ndash; Siena: Conference of Complex Systems 2025 &mdash; Talk: "Measuring traffic from GPS data"
* Sep 2024 &ndash; Exeter: Conference of Complex Systems 2024 &mdash; Talk: "Monocentrism and phase transition in traffic systems"
* Sep 2022 &ndash; Firenze: Iniziativa specifica BIOPHYS INFN &mdash; Talk: "Data driven dynamical model pedestrian flows in Venice"
* Jun 2022 &ndash; Catania: Mediterranean School of Complex Systems
* Jun 2022 &ndash; Como: Statistical Physics of Deep Learning

Certifications
======
* Oct 2024 &ndash; INFN: XV International School on Architectures, tools and methodologies for developing efficient large scale scientific computing applications (ESC24)

Teaching
======
  <ul>{% for post in site.teaching reversed %}
    {% include archive-single-cv.html %}
  {% endfor %}</ul>
{% endcomment %}
