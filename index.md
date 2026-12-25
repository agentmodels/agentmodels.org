---
layout: default
title: "Modeling Agents with Probabilistic Programs"
---

<h1>Modeling Agents with Probabilistic Programs</h1>

<p class="authors">{% include authors.html %}</p>

<img src="/assets/img/maze.png" id="cover" alt="" width="1300" height="848" />

This book describes and implements models of rational agents for (PO)MDPs and Reinforcement Learning. One motivation is to create richer models of human planning, which capture human biases and bounded rationality. 

Agents are implemented as differentiable functional programs in a probabilistic programming language based on Javascript. Agents plan by recursively simulating their future selves or by simulating their opponents in multi-agent games. Our agents and environments run directly in the browser and are easy to modify and extend.

<span class="abstract-links">The book assumes basic programming experience but is otherwise self-contained. It includes short introductions to <a href="/chapters/3-agents-as-programs.html#planning_as">"planning as inference"</a>, [MDPs](/chapters/3a-mdp.html), [POMDPs](/chapters/3c-pomdp.html), [inverse reinforcement learning](/chapters/4-reasoning-about-agents.html), [hyperbolic discounting](/chapters/5a-time-inconsistency.html), [myopic planning](/chapters/5c-myopic.html), and [multi-agent planning](/chapters/7-multi-agent.html).</span>

For more information about this project, contact [Owain Evans](https://owainevans.github.io) or [Andreas Stuhlmüller](https://stuhlmueller.org). 


### Table of contents

<ol class="toc">
{% assign sorted_pages = site.pages | sort: "name" %}
{% assign part = 0 %}{% assign sub = 0 %}
{% for p in sorted_pages %}{% if p.layout == 'chapter' and p.hidden != true and p.status != 'stub' %}
{% if p.is_section %}{% assign part = part | plus: 1 %}{% assign sub = 0 %}{% assign number = part %}{% else %}{% assign sub = sub | plus: 1 %}{% assign number = part | append: '.' | append: sub %}{% endif %}
<li class="{% if p.is_section %}part{% else %}sub{% endif %}"><a href="{{ site.baseurl }}{{ p.url }}"><span class="number">{{ number }}</span><span class="title">{{ p.title }}</span><span class="about">{{ p.description }}</span></a></li>
{% endif %}{% endfor %}
<li class="part"><a href="{{ site.baseurl }}/editor.html"><span class="number"></span><span class="title">Interactive editor</span></a></li>
</ol>


### Citation

Please cite this book as:

Owain Evans, Andreas Stuhlmüller, John Salvatier, and Daniel Filan (electronic). *Modeling Agents with Probabilistic Programs.* Retrieved <span class="date"></span> from `https://agentmodels.org`.

<details class="bibtex"><summary>bibtex</summary>
<pre id="bibtex">
@misc{agentmodels,
  title = {% raw %}{{Modeling Agents with Probabilistic Programs}}{% endraw %},
  author = {Evans, Owain and Stuhlm\"{u}ller, Andreas and Salvatier, John and Filan, Daniel},
  year = {2017},
  howpublished = {\url{https://agentmodels.org}},
  note = {Accessed: <span class="date"></span>}
}
</pre>
</details>


### Open source

- [Book content](https://github.com/agentmodels/agentmodels.org)<br/>
  Markdown code for the book chapters
- [WebPPL](http://webppl.org)<br/>
  A probabilistic programming language for the web
- [WebPPL-Agents](https://github.com/agentmodels/webppl-agents)<br/>
  A library for modeling MDP and POMDP agents in WebPPL<br/>

### Acknowledgments

We thank Noah Goodman for helpful discussions, all WebPPL contributors for their work, and Long Ouyang for <a href="http://github.com/probmods/webppl-viz">webppl-viz</a>. This work was supported by Future of Life Institute grant 2015-144846 and by the <a href="https://en.wikipedia.org/wiki/Future_of_Humanity_Institute">Future of Humanity
Institute</a> (Oxford).
