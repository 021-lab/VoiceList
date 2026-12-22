/** Дашборд: закладка SmileMe Shell над «Задачами» Гейтвея.
 *  По команде «покажи задачи» — список открытых задач; нажатие открывает разговор с задачей.
 *  Голос приходит фразами слушателя оболочки (listener.utterance); ответ показывается и
 *  произносится синтезом речи телефона. Без оболочки страница работает кнопками и полем ввода.
 *  В тексте страницы нет обратных кавычек: он лежит в шаблонной строке. */
export const DASHBOARD_PAGE = String.raw`<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>Дашборд</title>
<style>
:root{--bg:#fff;--fg:#111;--mute:#6b6b70;--line:#e6e6ea;--card:#f5f5f7;--acc:#0a66ff;--me:#0a66ff;--meFg:#fff;--warn:#c0392b}
@media (prefers-color-scheme:dark){:root{--bg:#000;--fg:#f2f2f2;--mute:#9a9aa0;--line:#26262a;--card:#151517;--acc:#4c8dff;--me:#2d6cff}}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent}
html,body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.35 -apple-system,system-ui,sans-serif}
body{padding:env(safe-area-inset-top) 0 env(safe-area-inset-bottom)}
header{position:sticky;top:0;background:var(--bg);display:flex;align-items:center;gap:8px;padding:14px 16px 10px;border-bottom:1px solid var(--line);z-index:2}
header h1{font-size:20px;margin:0;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
button{font:inherit;border:0;background:none;color:var(--acc);padding:8px 10px;border-radius:10px}
button.solid{background:var(--acc);color:#fff}
.hidden{display:none!important}
#idle{display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:70vh;gap:18px;color:var(--mute);text-align:center;padding:24px}
#idle .say{font-size:22px;color:var(--fg)}
.row{display:flex;gap:10px;align-items:flex-start;padding:12px 16px;border-bottom:1px solid var(--line)}
.dot{width:10px;height:10px;border-radius:50%;margin-top:7px;flex:none;background:var(--mute)}
.dot.Focus{background:#ff9f0a}.dot.Open{background:var(--acc)}.dot.Pause{background:var(--line)}.dot.Done{background:#34c759}
.row .t{flex:1;min-width:0}.row .p{color:var(--mute);font-size:13px;margin-top:2px}
.badge{font-size:12px;color:var(--mute);white-space:nowrap;margin-top:3px}
#task .meta{padding:6px 16px 0;color:var(--mute);font-size:14px}
#task .subs{padding:6px 16px 10px;font-size:14px;color:var(--mute)}
#chat{padding:8px 12px 120px;display:flex;flex-direction:column;gap:8px}
.msg{max-width:84%;padding:9px 12px;border-radius:16px;background:var(--card);white-space:pre-wrap;word-wrap:break-word}
.msg.user{align-self:flex-end;background:var(--me);color:var(--meFg)}
.msg.system{align-self:center;background:none;color:var(--mute);font-size:13px}
.msg.agent{border:1px solid var(--line);background:none}
.msg .who{display:block;font-size:12px;color:var(--mute);margin-bottom:2px}
.msg.thinking{color:var(--mute)}
#bar{position:fixed;left:0;right:0;bottom:0;background:var(--bg);border-top:1px solid var(--line);padding:8px 10px calc(8px + env(safe-area-inset-bottom));display:flex;gap:8px}
#bar input{flex:1;font:inherit;padding:10px 12px;border-radius:20px;border:1px solid var(--line);background:var(--card);color:var(--fg);min-width:0}
#heard{position:fixed;left:12px;right:12px;bottom:76px;text-align:center;color:var(--mute);font-size:14px;pointer-events:none}
.empty{padding:40px 16px;color:var(--mute);text-align:center}
</style></head><body>
<header><button id="back" class="hidden" aria-label="Назад">‹</button><h1 id="title">Дашборд</h1><button id="mic" class="hidden">🎙</button></header>
<main>
  <section id="idle"><div class="say">Скажи «покажи задачи»</div><button class="solid" id="show">Показать задачи</button><div id="nobridge" class="hidden">Открыто не в оболочке: голос недоступен</div></section>
  <section id="list" class="hidden"></section>
  <section id="task" class="hidden"><div class="meta" id="meta"></div><div class="subs" id="subs"></div><div id="chat"></div></section>
</main>
<div id="heard"></div>
<form id="bar" class="hidden"><input id="line" placeholder="Сказать задаче…" autocomplete="off" enterkeyhint="send"><button class="solid" type="submit">↑</button></form>
<script>
(function(){
  var $=function(id){return document.getElementById(id)};
  var shell=window.shell&&window.shell.contract>=1?window.shell:null;
  var state={view:'idle',tasks:[],task:null,taskId:null,poll:null,speaking:false,lastSpoken:'',quietUntil:0};
  var STATUS={Open:'открыта',Focus:'в фокусе',Pause:'на паузе',Done:'сделана',Archive:'в архиве',Info:'заметка'};
  function api(path,opt){opt=opt||{};opt.headers={'Content-Type':'application/json'};return fetch('/gw/v1'+path,opt).then(function(r){return r.json().then(function(b){if(!r.ok)throw new Error((b&&b.error)||('HTTP '+r.status));return b})})}
  function el(tag,cls,text){var e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e}
  function toast(t){if(shell&&shell.has('toast'))shell.toast(t).catch(function(){});else{$('heard').textContent=t;setTimeout(function(){if($('heard').textContent===t)$('heard').textContent=''},3000)}}
  function haptic(k){if(shell&&shell.has('haptics'))shell.haptic(k).catch(function(){})}
  function norm(s){return String(s||'').toLowerCase().replace(/ё/g,'е').replace(/[^a-zа-я0-9 ]+/g,' ').replace(/\s+/g,' ').trim()}
  function speak(text){
    if(!window.speechSynthesis||!text)return;
    try{speechSynthesis.cancel();var u=new SpeechSynthesisUtterance(text);u.lang='ru-RU';u.rate=1.15;
      state.speaking=true;state.lastSpoken=norm(text);
      u.onend=u.onerror=function(){state.speaking=false;state.quietUntil=Date.now()+1500};
      speechSynthesis.speak(u)}catch(e){}
  }
  function show(view){
    state.view=view;['idle','list','task'].forEach(function(v){$(v).classList.toggle('hidden',v!==view)});
    $('back').classList.toggle('hidden',view!=='task');$('bar').classList.toggle('hidden',view!=='task');
    $('title').textContent=view==='task'&&state.task?state.task.title:view==='list'?'Задачи':'Дашборд';
    if(view!=='task'&&state.poll){clearInterval(state.poll);state.poll=null}
    if(view!=='task'&&state.taskId){state.taskId=null;focus(null)}
    window.scrollTo(0,0);
  }
  function loadList(){state.query='';return api('/tasks').then(function(b){state.tasks=b.tasks;renderList()})}
  function search(words){
    return api('/tasks?q='+encodeURIComponent(words)).then(function(b){
      if(b.tasks.length===1)return openTask(b.tasks[0].id);
      state.query=words;state.found=b.tasks;renderList();show('list');$('title').textContent='Найдено: '+b.tasks.length;
      if(!b.tasks.length)speak('Не нашёл задач про '+words);
    }).catch(function(e){toast(e.message)})
  }
  function focus(id,title){
    api('/focus',{method:'PUT',body:JSON.stringify({taskId:id||null})}).catch(function(){});
    if(shell&&shell.has('events'))shell.emit('task.focus',{taskId:id||null,title:title||null}).catch(function(){});
  }
  function renderList(){
    var box=$('list');box.textContent='';var list=state.query?state.found:state.tasks;
    if(state.query)box.appendChild(el('div','meta','По запросу «'+state.query+'»'));
    if(!list.length){box.appendChild(el('div','empty',state.query?'Ничего не нашёл':'Открытых задач нет'));return}
    list.forEach(function(t){
      var r=el('div','row');r.appendChild(el('span','dot '+t.status));
      var m=el('div','t');m.appendChild(el('div',null,t.title));
      var p=[];if(t.path.length)p.push(t.path.join(' › '));if(t.deadline)p.push('до '+t.deadline);if(t.openChildren)p.push(t.openChildren+' подзадач');
      if(p.length)m.appendChild(el('div','p',p.join(' · ')));r.appendChild(m);
      var b=[];if(t.agent)b.push(t.agent.status==='ответ принят'?'агент ответил':'у агента');else if(t.talk)b.push('💬 '+t.talk.count);
      if(b.length)r.appendChild(el('span','badge',b.join(' ')));
      r.onclick=function(){haptic('light');openTask(t.id)};box.appendChild(r);
    });
  }
  function showTasks(){return loadList().then(function(){show('list')}).catch(function(e){toast('Не загрузилось: '+e.message)})}
  function openTask(id){state.taskId=id;return loadTask(true).then(function(){show('task');focus(id,state.task&&state.task.title);
    if(state.poll)clearInterval(state.poll);state.poll=setInterval(function(){loadTask(false)},4000)}).catch(function(e){toast(e.message)})}
  var seen={};
  function loadTask(first){
    var id=state.taskId;return api('/tasks/'+encodeURIComponent(id)).then(function(b){
      if(id!==state.taskId)return;state.task=b.task;renderTask(b,first)})
  }
  function renderTask(b,first){
    var t=b.task;$('title').textContent=t.title;
    var meta=[STATUS[t.status]||t.status];if(t.deadline)meta.push('до '+t.deadline);if(t.path.length)meta.push(t.path.join(' › '));
    if(b.agents.length)meta.push(b.agents[b.agents.length-1].status==='ответ принят'?'агент ответил':'у агента');
    $('meta').textContent=meta.join(' · ');
    if(b.agents.length){var url=b.agents[b.agents.length-1].url;var c=el('button',null,'Скопировать ссылку для агента');c.style.padding='4px 0';
      c.onclick=function(){(navigator.clipboard?navigator.clipboard.writeText(url):Promise.reject()).then(function(){toast('Ссылка скопирована')},function(){toast(url)})};$('meta').appendChild(document.createElement('br'));$('meta').appendChild(c)}
    $('subs').textContent=b.subtasks.length?b.subtasks.map(function(s){return (s.status==='Done'?'✓ ':'○ ')+s.title}).join('\n'):'';
    $('subs').style.whiteSpace='pre-line';
    var chat=$('chat');chat.textContent='';
    if(!b.dialog.length)chat.appendChild(el('div','msg system','Скажи задаче, что сделать: «отметь выполненной», «добавь подзадачу…», «поручи агенту»'));
    b.dialog.forEach(function(m){
      var key=m.role+':'+m.n;
      var d=el('div','msg '+m.role+(m.state==='thinking'?' thinking':''));
      if(m.role==='agent')d.appendChild(el('span','who','агент'+(m.client&&m.client!=='agent'?' · '+m.client:'')));
      d.appendChild(document.createTextNode(m.state==='thinking'?'думаю…':m.text));chat.appendChild(d);
      var done=(m.role==='assistant'&&m.state!=='thinking')||m.role==='agent';
      if(done&&!seen[key]){seen[key]=1;if(!first)speak(m.text)}
    });
    if(first)window.scrollTo(0,document.body.scrollHeight);
  }
  function say(text){
    var id=state.taskId;if(!id||!text)return;
    if(/^(поручи|передай|отдай)\s+(это\s+)?(агенту|гроку|боту)/.test(norm(text)))return delegate(text);
    return api('/tasks/'+encodeURIComponent(id)+'/say',{method:'POST',body:JSON.stringify({text:text})})
      .then(function(){return loadTask(false)}).then(function(){window.scrollTo(0,document.body.scrollHeight)}).catch(function(e){toast(e.message)})
  }
  function delegate(text){
    var note=text.replace(/^\s*(поручи|передай|отдай)\s+(это\s+)?(агенту|гроку|боту)[\s,:.-]*/i,'');
    return api('/tasks/'+encodeURIComponent(state.taskId)+'/delegate',{method:'POST',body:JSON.stringify({note:note})})
      .then(function(b){toast(b.delivery.status==='sent'?'Поручено агенту':'Задача для агента создана, ссылка в разговоре');return loadTask(false)}).catch(function(e){toast(e.message)})
  }
  function command(raw){
    var text=String(raw||'').trim(),q=norm(text);if(!q)return;
    // Свой голос телефона слушатель тоже слышит: фразу во время речи и сразу после — пропускаем.
    if(state.speaking||Date.now()<state.quietUntil)return;
    if(state.lastSpoken&&(state.lastSpoken.indexOf(q)>=0&&q.length>8))return;
    $('heard').textContent='«'+text+'»';setTimeout(function(){if($('heard').textContent==='«'+text+'»')$('heard').textContent=''},4000);
    if(/(покажи|открой|выведи|какие|список|все)\s.*(задач|дела)|^(задачи|мои задачи|список задач)$/.test(q)&&!/задачу\s+\S/.test(q))return showTasks();
    if(/^(назад|закрой|к списку|выйди|хватит)( задачу)?$/.test(q)){if(state.view==='task')return showTasks();return show('idle')}
    var find=/^(найди|поищи|ищи|где|открой|покажи|давай|поговорим о|поговорим про|задачи про|задача про)\s+(мне\s+)?(задачу\s+|задачи\s+)?(про\s+|о\s+|об\s+)?(.+)$/.exec(q);
    if(find&&state.view!=='task')return search(find[5]);
    if(state.view==='task')return say(text);
    // В списке любая другая фраза — поиск по задачам.
    if(state.view==='list')return search(text);
    toast('Скажи «покажи задачи» или «найди задачу …»');
  }
  $('show').onclick=function(){haptic('light');showTasks()};
  $('back').onclick=function(){showTasks()};
  $('bar').onsubmit=function(e){e.preventDefault();var v=$('line').value.trim();if(!v)return;$('line').value='';say(v)};
  if(shell){
    shell.on('listener.utterance',function(e){command(e&&e.data&&e.data.text)});
    shell.on('listener.partial',function(e){if(e&&e.data&&e.data.text)$('heard').textContent=e.data.text});
    if(shell.has('listener')){
      $('mic').classList.remove('hidden');
      var paint=function(on){$('mic').style.opacity=on?'1':'.4'};
      shell.listener.state().then(function(s){paint(s.on)}).catch(function(){});
      shell.on('listener.state',function(e){paint(e&&e.data&&e.data.on)});
      $('mic').onclick=function(){shell.listener.state().then(function(s){return s.on?shell.listener.stop():shell.listener.start()}).then(function(){return shell.listener.state()}).then(function(s){paint(s.on)}).catch(function(e){toast(e.message||'Слушатель недоступен')})};
    }
    if(shell.has('events'))shell.emit('dashboard.opened',{}).catch(function(){});
  } else $('nobridge').classList.remove('hidden');
  document.addEventListener('visibilitychange',function(){if(!document.hidden&&state.view==='task')loadTask(false);if(!document.hidden&&state.view==='list')loadList()});
  window.dashboard={command:command};
})();
</script></body></html>`;
