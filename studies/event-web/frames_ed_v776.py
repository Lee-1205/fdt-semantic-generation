"""Fresh controlled English probes. Annotation metadata stays outside the worker."""
def samples():
    frames=[
      ("Once the road to the cabin was open again, a clerk at the visitor center said","tourists","missed the last bus on Friday"),
      ("The director of a museum near the harbor told a reporter","students","dropped the course on Monday"),
      ("During the evening broadcast the woman who had spoken with the police reported","drivers","lost their jobs on Tuesday"),
      ("The doctor from the city hospital who spoke at the meeting explained","patients","left the building on Saturday"),
      ("As the band played at the end of the street, the owner of a nearby shop noticed","children","fell into the water on Sunday"),
      ("The manager who knew about the delays on the line confirmed in a letter","workers","missed the train on Wednesday"),
      ("After the heavy rain had stopped and the bridge had opened again, the driver said","families","lost their homes on Thursday"),
      ("In a letter to the parents of the children on the school team, a teacher wrote","players","won the race on Monday"),
      ("The young reporter who was standing by the front gate heard","visitors","missed the opening on Tuesday"),
      ("A nurse at a hospital in a small town near the coast told the local paper","residents","died in the fire on Friday"),
      ("When the final report of the committee arrived in the office, the mayor learned","officers","lost their jobs on Wednesday"),
      ("The captain who had taken the ship into the harbor before the storm told us","sailors","missed the show on Saturday")
    ]
    result=[]
    for i,(prefix,noun,tail) in enumerate(frames):
        for direction in ['quantity','action','neutral']:
            word=['almost','nearly'][i%2] if direction!='neutral' else ['usually','normally','often'][i%3]
            n=246+7*i
            top=f'{word} {n} {noun}' if direction!='action'else f'{n} {noun} {word}'
            result.append(dict(x=f'{prefix} that {top} {tail}.',kind=direction,num=n,noun=noun,modifier=word,verb=tail.split()[0]))
    return result
