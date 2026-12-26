
"use strict";
const el = id => document.getElementById(id);
function fail(message) {
  el('error').textContent = 'Verification stopped. ' + message;
  el('error').hidden = false;
  el('lab').hidden = true;
}
window.addEventListener('error', e => fail(e.message));
const raw = JSON.parse(el('records').textContent);
const large=!!el('positions');
const codes=large?JSON.parse(el('positions').textContent):{};
const starts = large?['38','145','16','44','82','196']:['328','C85','0CD','3D8','ED5'], rules = ['CBAA','ACBBA'];
const offsets = ['000','001','002','010','011','012','020','021','022'], shifts = [0,1,2];
let rule='CBAA', start=starts[0], offset='012', axis='xy', order='012';
const orders=['012','021','102','120','201','210'], axes=['xy','yx'];
const protocol=(r,a=axis,o=order)=>large?[r,a,o].join('/'):r;
const protocols=large?rules.flatMap(r=>axes.flatMap(a=>orders.map(o=>protocol(r,a,o)))):rules;
const lastSize=(starts.length-2)*3;
const labelFor=(a,o)=>a[0]+' first · '+o;
const specification=()=>large?' · '+axis[0]+' first · senders '+order:'';
const sum = a => a.reduce((x,y) => x+y, 0);
const rotate = (o,t) => [...o].map(x => (Number(x)+t)%3).join('');
const sign = n => n>0 ? 'pos' : n<0 ? 'neg' : '';
const signed = n => n>0 ? '+'+n : n<0 ? '−'+(-n) : '0';
function frac(n,d,showSign=false) {
  if(!Number.isSafeInteger(n) || !Number.isSafeInteger(d) || d<=0) throw Error('Invalid fraction');
  let a=Math.abs(n), b=d;
  while(b) [a,b]=[b,a%b];
  return (showSign ? signed(n/a) : String(n/a)) + (d===a ? '' : '/'+(d/a));
}
function comparisons(r,s,o) {
  const rows=raw[r][s];
  return shifts.map(t=>{
    const i=rotate('000',t), j=rotate(o,t);
    const base=rows[i], target=rows[j];
    return {t,i,j,base,target,gap:sum(base)-sum(target)};
  });
}
const totals = {};
function verify(){
  for (const r of protocols) {
    totals[r]={};
    for(const s of starts) {
      if(Object.keys(raw[r][s]).length!==27) throw Error('Missing rows for '+r+' '+s);
      for(const o of offsets) for(const t of shifts) {
        const ts=raw[r][s][rotate(o,t)];
        if(!ts || ts.length!==3 || !ts.every(x=>Number.isInteger(x)&&x>0&&x<=(large?25:13)))
          throw Error('Invalid row for '+[r,s,o,t].join(' '));
      }
    }
    for(const o of offsets){
      const gaps=starts.map(s=>sum(comparisons(r,s,o).map(x=>x.gap)));
      const first=sum(gaps.slice(0,2)), last=sum(gaps.slice(2));
      totals[r][o]={gaps,first,last};
      if(o==='000' ? gaps.some(Boolean) : first<2 || last> -1)
        throw Error('Column bound failed for '+r+' '+o);
    }
  }
  el('status').textContent=large?'✓ 192 nonsync columns + 24 sync':'✓ 18 columns checked';
}
function buttons(id,list,callback){
  for(const v of list){
    const b=document.createElement('button');
    b.dataset.value=v; b.textContent=axes.includes(v)?v[0]:v;
    b.onclick=()=>{callback(v); draw()};
    el(id).append(b);
  }
}
function bigGeometry(){
  const robotCells=codes[start].match(/../g).map(pair=>[...pair].map(Number));
  const targets=[[0,1],[4,6],[7,1]], labels=[];
  let svg='<g font-family="Consolas,monospace" text-anchor="middle" font-size="13" fill="#526574">';
  const px=x=>39+x*38, py=y=>302-y*38;
  for(let x=0;x<8;x++){
    svg+='<text x="'+px(x)+'" y="339">'+x+'</text><text x="9" y="'+(py(x)+4)+'">'+x+'</text>';
    for(let y=0;y<8;y++)svg+='<rect x="'+(px(x)-18)+'" y="'+(py(y)-18)+'" width="36" height="36" rx="4" fill="#fff" stroke="#d3dfda"/>';
  }
  svg+='<text x="9" y="17">y</text><text x="337" y="339">x</text>';
  [...targets,...robotCells].forEach(([x,y],i)=>{
    const label=i<3?'T'+i:'R'+(i-3), full=label+' ('+x+','+y+')';
    labels.push(full);
    svg+='<g transform="translate('+px(x)+','+py(y)+')"><title>'+full+'</title>';
    svg+=i<3?'<rect x="-12" y="-12" width="24" height="24" rx="3" transform="rotate(45)" fill="#ffc366"/>':'<circle r="15" fill="#152e40"/>';
    svg+='<text y="5" font-size="14" font-weight="bold" fill="'+(i<3?'#402b09':'white')+'">'+(i<3?label:i-3)+'</text></g>';
  });
  el('plot').innerHTML=svg+'</g>';
  el('plot').setAttribute('aria-label','Start '+start+'. '+labels.join(', '));
  el('coords').textContent=labels.slice(3).join(' · ');
  el('sourceCode').textContent='Start '+start+' · '+codes[start];
  el('distanceNote').textContent='Start '+start+' · count the horizontal and vertical edges to each target.';
  el('distances').tBodies[0].innerHTML=robotCells.map(([x,y],i)=>{
    const d=targets.map(([u,v])=>Math.abs(x-u)+Math.abs(y-v));
    const m=Math.min(...d);
    if(d.filter(n=>n===m).length!==1) throw Error('Tied nearest target at '+start);
    return '<tr><th scope="row">'+i+'</th>'+d.map(n=>'<td>'+n+'</td>').join('')+'<td class="pos">T'+d.indexOf(m)+'</td></tr>';
  }).join('');
}
function geometry(){
  if(large)return bigGeometry();
  const xy = n => [50 + (n>>2)*55, 198 - (n%4)*55];
  let s='<g font-family="Consolas,monospace" text-anchor="middle" font-size="12" fill="#546873">';
  for(let n=0;n<16;n++){
    const [x,y]=xy(n);
    s+='<rect x="'+(x-26)+'" y="'+(y-26)+'" width="52" height="52" fill="#fff" rx="5" stroke="#d3dfda"/>';
    if(!(n%4))s+='<text x="'+x+'" y="241">'+(n>>2)+'</text>';
    if(n<4)s+='<text x="10" y="'+(y+4)+'">'+n+'</text>';
  }
  s+='<text x="10" y="16">y</text><text x="245" y="241">x</text>';
  const labels=[];
  [1,4,6,...[...start].map(c=>parseInt(c,16))].forEach((n,i)=>{
    const [x,y]=xy(n);
    const text=i<3?'T'+i:String(i-3);
    const label=(i<3?'Target ':'Robot ')+text+' at ('+(n>>2)+','+(n%4)+')';
    if(i>=3)labels.push(label.replace('Robot ','R').replace(' at ',' '));
    s+='<g transform="translate('+x+','+y+')"><title>'+label+'</title>';
    if(i<3)s+='<rect width="32" height="32" x="-16" y="-16" rx="5" transform="rotate(45)" fill="#ffc366"/>';
    else s+='<circle r="19" fill="#152e40"/>';
    s+='<text y="5" font-size="15" font-weight="bold" fill="'+(i<3?'#402b09':'white')+'">'+text+'</text></g>';
  });
  el('plot').innerHTML=s+'</g>';
  el('plot').setAttribute('aria-label','Map A. T0 (0,1), T1 (1,0), T2 (1,2). '+labels.join(', '));
  el('coords').textContent=labels.join('  ·  ');
}
function score(){
  const rows=comparisons(protocol(rule),start,offset);
  const f=ts=>'<td><strong>'+sum(ts)+'</strong><small>'+ts.join('+')+'</small></td>';
  const base=sum(rows.map(x=>sum(x.base))), target=sum(rows.map(x=>sum(x.target))), gap=base-target;
  el('title').textContent=large?rule+' · start '+start+' · offset '+offset:rule+' · '+start+' · '+offset;
  const table=el('scores');
  table.tBodies[0].innerHTML=rows.map(x=>'<tr><th scope="row">+'+x.t+'</th><td>'+x.i+'</td>'+f(x.base)+'<td>'+x.j+'</td>'+f(x.target)+'<td class="'+sign(x.gap)+'">'+signed(x.gap)+'</td></tr>').join('');
  table.tFoot.innerHTML='<tr><th scope="row" colspan="2">Sum</th><td>'+base+'</td><td></td><td>'+target+'</td><td class="'+sign(gap)+'">'+signed(gap)+'</td></tr>';
  el('result').className='result bg '+sign(gap);
  el('explain').textContent='Mean gap · ('+base+' − '+target+') ÷ 3';
  el('avg').textContent=frac(gap,3,true);
}
function ages(){
  const k=Number(el('sender').value);
  el('sends').textContent='Sync 0, 1, 2  ·  Offset '+shifts.map(t=>rotate(offset,t)[k]).join(', ');
  const fill=(id,ticks)=>el(id).innerHTML='<thead><tr><th>Tick</th>'+ticks.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+
    shifts.map(s=>'<tr><th>Slot '+s+'</th>'+ticks.map(t=>t<=s?'<td class="absent">–</td>':'<td>'+(1+(t-s-1)%3)+'</td>').join('')+'</tr>').join('')+'</tbody>';
  fill('ages',Array.from({length:13},(_,i)=>i));
  if(large) fill('laterAges',Array.from({length:12},(_,i)=>13+i));
}
function matrix(){
  const c=totals[protocol(rule)], h=o=>o===offset?' class="current"':'';
  const cell=(s,i,o)=>{
    const v=c[o].gaps[i];
    return '<td'+h(o)+'><button data-s="'+s+'" data-o="'+o+'" class="'+sign(v)+'" aria-label="Start '+s+', offset '+o+', gap '+signed(v)+'" aria-pressed="'+(s===start&&o===offset)+'">'+signed(v)+'</button></td>';
  };
  let markup='<thead><tr><th>Start</th>'+offsets.map(o=>'<th scope="col"'+h(o)+'><button data-o="'+o+'" aria-pressed="'+(o===offset)+'">'+o+'</button></th>').join('')+'</tr></thead><tbody>';
  starts.forEach((s,i)=>{
    markup+='<tr class="'+(i===2?'space':'')+'"><th scope="row"'+(s===start?' class="current"':'')+'><button data-s="'+s+'" aria-pressed="'+(s===start)+'">'+s+'</button></th>'+offsets.map(o=>cell(s,i,o)).join('')+'</tr>';
    if(i===1 || i===starts.length-1){
      const key=i===1?'first':'last';
      markup+='<tr class="total" id="'+key+'"><th scope="row">'+(i===1?'First two':(large?'Last four':'Last three'))+'</th>'+offsets.map(o=>'<td class="'+sign(c[o][key])+(o===offset?' current':'')+'">'+signed(c[o][key])+'</td>').join('')+'</tr>';
    }
  });
  el('matrix').innerHTML=markup+'</tbody>';
  el('matrixTitle').textContent=rule+specification()+' · summed gaps';
  el('inspect').textContent='Check the three rotations for '+rule+specification()+' · '+start+' · '+offset+' ↑';
  el('matrix').querySelectorAll('button').forEach((b,i)=>{
    b.onclick=()=>{
      start=b.dataset.s||start; offset=b.dataset.o||offset;
      draw();
      el('matrix').querySelectorAll('button')[i].focus({preventScroll:true});
    };
  });
  const v=c[offset];
  el('posProof').textContent=offset+' gives '+signed(v.first)+' ÷ 6 = '+frac(v.first,6,true)+' on average.';
  el('negProof').textContent=offset+' gives '+signed(v.last)+' ÷ '+lastSize+' = '+frac(v.last,lastSize,true)+' on average.';
}
function draw(){
  const pressed=[['rules',rule],['rules2',rule],['starts',start],['offsets',offset]];
  if(large){
    pressed.push(['axis',axis],['axis2',axis],['orders',order],['orders2',order]);
    el('settingNote').textContent='Both schedules use '+axis[0]+' first and process senders in order '+order+'.';
    el('activeOrder').textContent='For both rules · '+axis[0]+' first · sender order '+order+'. Change these settings in step 2.';
  }
  for(const [key,v] of pressed)
    for (const b of el(key).children) b.setAttribute('aria-pressed',b.dataset.value===v);
  geometry(); score(); ages(); matrix();
  el('single').textContent='Use '+offset+' only';
  if(large){
    el('addJoint').textContent='Add '+rule+specification()+' · '+offset;
    mix();
    for(const b of el('audit').querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset.key===protocol(rule));
  }
}
function mix(){
  const w=offsets.map(o=>el('w'+o).valueAsNumber);
  const total=sum(w), q=total-w[0];
  const valid=w.every(n=>Number.isInteger(n)&&n>=0&&n<=999) && total>0;
  el('invalid').hidden=valid;
  el('mix').hidden=!valid;
  offsets.forEach((o,i)=>{
    el('p'+o).textContent=valid ? frac(w[i],total) : '–';
    el('m'+o).value=valid ? w[i]/total : 0;
  });
  if(!valid){
    el('invalid').textContent=total===0 ? 'Give at least one offset a positive weight.' : 'Enter a whole number from 0 to 999 for every offset.';
    return;
  }
  el('qline').innerHTML='<span>Probability outside sync &nbsp; <b>q = '+frac(q,total)+'</b></span><span class="num">q/3 = '+frac(q,3*total)+' &nbsp; −q/'+lastSize+' = '+frac(-q,lastSize*total,true)+'</span>';
  el('results').tBodies[0].innerHTML=rules.map(r=>{
    const column=key=>sum(offsets.map((o,i)=>w[i]*totals[protocol(r)][o][key]));
    const a=column('first'), b=column('last');
    if(a<2*q||b> -q) throw Error('Weighted bounds failed for '+r);
    const cell=(n,d)=>'<td class="'+sign(n)+'"><strong>'+frac(n,d,true)+'</strong><small>'+signed(n)+' / '+d+'</small></td>';
    return '<tr><th scope="row">'+r+'</th>'+cell(a,6*total)+cell(b,lastSize*total)+'<td class="ok">✓ '+(q?'Verified':'Equality')+'</td></tr>';
  }).join('');
  el('means').tBodies[0].innerHTML=starts.map((s,j)=>{
    const cells=rules.map(r=>{
      const n=sum(offsets.map((o,i)=>w[i]*totals[protocol(r)][o].gaps[j]));
      return '<td class="'+sign(n)+'">'+frac(n,3*total,true)+'</td>';
    });
    return '<tr><th scope="row">'+s+'</th>'+cells.join('')+'</tr>';
  }).join('');
  el('conclusion').textContent=q ? 'Both rules have opposite signs across the two groups. Each second line shows the weighted sum over the total weight times 6 or '+lastSize+'.' : 'No draw separates the slots. Both comparisons reduce to sync against itself.';
}
function preset(active){
  offsets.forEach(o=>el('w'+o).value=active.includes(o)?1:0);
  mix();
}
function audit(){
  const table=el('audit');
  for(const p of protocols){
    const sums=offsets.slice(1).map(o=>totals[p][o]);
    const row=table.tBodies[0].insertRow(), [r,a,k]=p.split('/');
    const button=document.createElement('button');
    button.textContent=r+' · '+labelFor(a,k);
    button.dataset.key=p;
    button.onclick=()=>{
      rule=r;axis=a;order=k;
      draw();
      el('s2').focus();
      el('s2').scrollIntoView();
    };
    row.insertCell().append(button);
    row.insertCell().textContent=signed(Math.min(...sums.map(v=>v.first)));
    row.insertCell().textContent=signed(Math.max(...sums.map(v=>v.last)));
  }
}
function jointRow(r,a,k,o,w){
  const row=document.createElement('div');
  row.className='jointRow';
  row.setAttribute('role','group');
  const picker=(label,items,choice)=>{
    const box=document.createElement('label'), control=document.createElement('select');
    box.textContent=label;
    for(const name of items)control.add(new Option(axes.includes(name)?name[0]+' first':name,name,false,name===choice));
    box.append(control); row.append(box);
  };
  picker('Rule',rules,r);
  picker('Move',axes,a);
  picker('Sender order',orders,k);
  picker('Offset',offsets,o);
  const label=document.createElement('label');
  label.textContent='Weight';
  const input=document.createElement('input');
  Object.assign(input,{type:'number',min:'0',max:'999',step:'1',inputMode:'numeric',value:w});
  label.append(input); row.append(label);
  const remove=document.createElement('button');
  remove.textContent='Remove';
  remove.onclick=()=>{row.remove();jointMean();el('addJoint').focus()};
  row.append(remove); el('jointRows').append(row);
  return row;
}
function jointMean(){
  let total=0,n=0,first=0,last=0;
  let index=0;
  for(const row of el('jointRows').children){
    row.setAttribute('aria-label','Combination '+(++index));
    const [r,a,k,o]=[...row.querySelectorAll('select')].map(x=>x.value);
    const w=row.querySelector('input').valueAsNumber;
    if(!Number.isInteger(w)||w<0||w>999){total=NaN;break}
    const v=totals[protocol(r,a,k)][o];
    first+=v.first*w; last+=v.last*w;
    total+=w;
    if(o!=='000')n+=w;
  }
  el('jointError').hidden=total>0;
  el('jointResult').hidden=!(total>0);
  if(!(total>0)){
    el('jointError').textContent=total===0?'Add at least one positive weight.':'Enter a whole number from 0 to 999 in every row.';
    return;
  }
  if(first<2*n||last> -n)throw Error('Joint bounds failed');
  const line=(x,d,den,op,bound)=>'<div><strong>'+x+'</strong><p class="num">'+frac(d,den*total,true)+' '+op+' '+frac(bound,den*total,true)+'</p><small>'+signed(d)+' / '+(den*total)+' before reduction</small></div>';
  el('jointResult').innerHTML='<p>Joint probability outside sync &nbsp; <b class="num">q = '+frac(n,total)+'</b></p><div class="proof">'+line('First two · mean ≥ q/3',first,6,'≥',2*n)+line('Last four · mean ≤ −q/12',last,12,'≤',-n)+'</div>';
}
function restoreJoint(){
  el('jointRows').replaceChildren();
  jointRow('CBAA','xy','012','000',1);
  jointRow('CBAA','yx','210','002',2);
  jointRow('ACBBA','xy','120','010',1);
  jointMean();
}
verify();
if(large){
  for(const suffix of ['','2']){
    buttons('axis'+suffix,axes,v=>axis=v);
    buttons('orders'+suffix,orders,v=>order=v);
  }
  el('s2').tabIndex=-1;
  audit();
  el('jointRows').addEventListener('input',jointMean);
  el('jointRows').addEventListener('change',jointMean);
  el('resetJoint').onclick=restoreJoint;
  el('addJoint').onclick=()=>{
    const next=jointRow(rule,axis,order,offset,1);
    jointMean();next.querySelector('select').focus();
  };
  restoreJoint();
}
buttons('rules',rules,v=>rule=v);
buttons('rules2',rules,v=>rule=v);
buttons('starts',starts,v=>start=v);
buttons('offsets',offsets,v=>offset=v);
el('sender').onchange=ages;
el('weights').innerHTML=offsets.map(o=>'<label>'+o+'<input id="w'+o+'" aria-label="Weight for '+o+'" type="number" min="0" max="999" step="1" inputmode="numeric" required><small id="p'+o+'"></small><meter id="m'+o+'" aria-label="Probability for '+o+'" min="0" max="1"></meter></label>').join('');
el('weights').addEventListener('input',mix);
el('equal').onclick=()=>preset(offsets);
el('even').onclick=()=>preset(['012','021']);
el('sync').onclick=()=>preset(['000']);
el('single').onclick=()=>preset([offset]);
draw();
preset(offsets);
el('lab').hidden=false;
