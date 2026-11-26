(function(){
  var h=document.createElement('div');h.className='hs';
  for(var k=0;k<8;k++){var s=document.createElement('span');s.style.cssText='left:'+Math.random()*96+'%;transform:scale('+(.6+Math.random())+');animation-duration:'+(14+Math.random()*14)+'s;animation-delay:-'+Math.random()*20+'s';h.appendChild(s)}
  document.body.appendChild(h);
  document.querySelectorAll('.subtitle').forEach(function(e){
    var d=document.createElement('span');d.className='dots';
    ['#f4b6c8','#f6c177','#b9e3a0','#8fd3f4','#a9b8f5','#c9a4f0','#f59bd0'].forEach(function(c,i){var x=document.createElement('i');x.style.cssText='background:'+c+';animation-delay:'+i*.15+'s';d.appendChild(x)});
    e.appendChild(d);
  });
})();