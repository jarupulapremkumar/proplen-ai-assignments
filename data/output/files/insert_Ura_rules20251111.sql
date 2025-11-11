INSERT INTO public.ura_rules (rule_id,rule_summary,measurement_basis) VALUES
	 ('Q1','GFA computation does not consider the thickness of wall finishes and is measured up to the middle of the external wall.','Middle of the external wall, excluding wall finishes.'),
	 ('Q2','GFA is measured up to the middle of windows and doors along the external wall.','Middle of window and door components.'),
	 ('Q3','GFA is measured up to the middle of the outermost vertical structures like railings, and if spaces beyond these structures are included as strata area, they are also included as GFA.','Middle of the outermost vertical structures.'),
	 ('Q4','GFA will be measured to the middle of curtain walls, similar to external walls, and any changes to curtain wall design must comply with permissible GFA.','Middle of the curtain wall.'),
	 ('Q5','In the absence of external walls or similar vertical structures, GFA is measured up to the edge of the covered area.','Edge of the covered area.'),
	 ('Q6','For walls between a GFA space and a non-GFA space, GFA is measured to the middle of the wall. If between two non-GFA spaces, the wall is excluded from GFA.','Middle of the wall between GFA and non-GFA spaces.'),
	 ('Q7','For a riser shaft next to an external wall, the inner half of the riser wall can be excluded from GFA, while the remaining covered areas are computed as GFA.','Middle of the riser shaft wall.'),
	 ('Q8','GFA is measured to the middle of the external wall, ignoring columns of varying thickness.','Middle of the external wall.'),
	 ('Q9','Revised GFA definitions apply to all developments, including landed and strata landed housing, with all proposed strata areas computed as GFA.','Middle of the walls for all proposed strata areas.'),
	 ('Q10','A 50mm offset is required for GFA demarcation of connecting walls with varying thickness to align with industry practices.','50mm offset for walls of different thicknesses.');
INSERT INTO public.ura_rules (rule_id,rule_summary,measurement_basis) VALUES
	 ('Q11','Spaces included as strata area for ownership demarcation but serving communal functions will be counted as GFA under the revised definition.','Included as GFA if part of strata area.'),
	 ('Q12','URA guidelines on size limits for residential spaces remain unchanged, but measurements will align with GFA computation to the middle of walls.','Middle of the walls for size determination.'),
	 ('Q13','QPs must reflect strata area demarcation in submission plans, and changes post-approval may impact GFA figures.','Strata boundaries must be included in submission plans.'),
	 ('Q14','Revised GFA definitions apply only to areas affected by A&A works, not requiring recomputation for untouched areas.','Only affected areas by A&A works.'),
	 ('Q15','Changes to approved GFA for developments before 1 Sep 1989 require updating to the prevailing GFA definition.','Update to prevailing GFA definition.'),
	 ('Q16','AC ledges will be computed as GFA if included as strata area, but can be excluded if retained as common property.','Included as GFA if part of strata area.'),
	 ('Q17','AC ledges with railings or screens are excluded from GFA up to 2m if common property, but included if part of strata area.','Exclusion up to 2m if common property.');
