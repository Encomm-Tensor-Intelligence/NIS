import React from "react";

// Static geometry and compositor-only motion keep benchmarking overhead small.
export const Flow = React.memo(function Flow() {
  const ribbons = Array.from({length: 78}, (_, i) => {
    const t = i / 77;
    return <path key={i} d={`M-5 ${161+t*20} C170 ${180-145*t} 213 ${18+191*t} 343 ${102+44*t}
      S510 ${236-262*t} 663 ${91-60*t} S795 ${10+198*t} 930 ${-30+125*t}`}
      opacity={.18 + .63*Math.pow(Math.sin(t*7), 6)} />;
  });
  return <svg className="flow" aria-hidden="true" viewBox="0 0 900 220" preserveAspectRatio="none">
    <defs>
      <linearGradient id="silk">
        <stop stopColor="#52edd2" stopOpacity="0"/><stop offset=".23" stopColor="#44d9d4"/>
        <stop offset=".46" stopColor="#9bfff0"/><stop offset=".63" stopColor="#46eed0"/>
        <stop offset=".82" stopColor="#74aeff"/><stop offset="1" stopColor="#b999ff"/>
      </linearGradient>
    </defs>
    <g fill="none" stroke="url(#silk)" strokeWidth=".95">{ribbons}</g>
    <g className="dust" fill="#c6fffa">{Array.from({length: 310}, (_, i) =>
      <circle key={i} cx={100+i*319.52%800} cy={i*i*3.771%220} r={i%9===0?1.55:.75} opacity={(i%7+1)*.106} />)}</g>
  </svg>;
});
